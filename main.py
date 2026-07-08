import gc
import torch
from fastapi import FastAPI, UploadFile, File, HTTPException, status
import httpx
from ultralytics import YOLO
import cv2
import numpy as np

app = FastAPI(
    title="Servicio de Detección de Reciclaje con YOLO - WinBin",
    description="API en Python para procesar imágenes con dos modelos especializados y retornar id_categoria.",
    version="1.1.0"
)

try:
    modelo_botellas = YOLO("botellas_best.pt")
    modelo_carton = YOLO("carton_best.pt")
except Exception as e:
    print(f"Error al cargar los modelos de YOLO: {e}")

@app.post("/api/ia/analizar")
async def analizar_imagen(id_session: int, file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="El archivo subido no es una imagen válida.")

    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    imagen = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if imagen is None:
        raise HTTPException(status_code=400, detail="No se pudo decodificar la imagen.")

    alto_img, ancho_img, _ = imagen.shape
    area_total_imagen = alto_img * ancho_img

    material_detectado = None  
    confianza_final = 0.0
    area_objeto_final = 0.0

    resultados_botellas = modelo_botellas(imagen, verbose=False)
    for res in resultados_botellas:
        for box in res.boxes:
            nombre_clase = res.names[int(box.cls[0])]
            if nombre_clase in ["plastic-bottle", "bottle"] and float(box.conf[0]) > 0.50:
                x1, y1, x2, y2 = map(float, box.xyxy[0])
                area_objeto_final = (x2 - x1) * (y2 - y1)
                confianza_final = float(box.conf[0])
                material_detectado = "botella"
                break
        if material_detectado:
            break

    if not material_detectado:
        resultados_carton = modelo_carton(imagen, verbose=False)
        for res in resultados_carton:
            for box in res.boxes:
                nombre_clase = res.names[int(box.cls[0])]
                if nombre_clase in ["cardboard", "carton"] and float(box.conf[0]) > 0.50:
                    x1, y1, x2, y2 = map(float, box.xyxy[0])
                    area_objeto_final = (x2 - x1) * (y2 - y1)
                    confianza_final = float(box.conf[0])
                    material_detectado = "carton"
                    break
            if material_detectado:
                break

    del imagen
    gc.collect()

    if not material_detectado:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Error: El objeto no es cartón ni una botella de plástico válida."
        )

    porcentaje_pantalla = (area_objeto_final / area_total_imagen) * 100
    
    if porcentaje_pantalla < 15:
        tamano_texto = "pequeño"
    elif porcentaje_pantalla <= 40:
        tamano_texto = "mediano"
    else:
        tamano_texto = "grande"

    
    id_categoria = 1
    id_material = 1

    if material_detectado == "botella":
        id_material = 2  # Botella = ID 2 en tu BD
        if tamano_texto == "pequeño":
            id_categoria = 1
        elif tamano_texto == "mediano":
            id_categoria = 2
        elif tamano_texto == "grande":
            id_categoria = 3
    else:  # Es cartón
        id_material = 1  # Carton = ID 1 en tu BD
        if tamano_texto == "pequeño":
            id_categoria = 4
        elif tamano_texto == "mediano":
            id_categoria = 5
        elif tamano_texto == "grande":
            id_categoria = 6

    url_guardada = f"https://misistema.com/storage/{file.filename}"

    datos_para_java = {
        "confianza": confianza_final,
        "utlImagen": url_guardada,
        "idSession": {
            "id_session": id_session
        },
        "material": {
            "id_material": id_material
        },
        "idCategoria": {  
            "id_categoria": id_categoria
        }
    }
    
   
    url_api_java = "https://expedited-requisite-mastiff.ngrok-free.dev/api/registroia/guardar-resultado"
    respuesta_java = None
    try:
        async with httpx.AsyncClient(timeout=1.0) as client:
            peticion = await client.post(url_api_java, json=datos_para_java)
            respuesta_java = {
                "status_code_java": peticion.status_code,
                "msg": "Resultado enviado a Spring Boot con éxito."
            }
    except Exception:
        respuesta_java = {
            "status_code_java": 500,
            "info": "Java backend no alcanzable",
        }

    return {
        "status": "éxito",
        "objeto_detectado": "Botella de Plástico" if id_material == 2 else "Cartón",
        "acertacion_confianza": round(confianza_final * 100, 2),
        "tamano_calculado": tamano_texto,
        "id_categoria_puntaje": id_categoria,  
        "envio_backend": respuesta_java
    }