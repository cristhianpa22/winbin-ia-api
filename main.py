import gc
import torch
from fastapi import FastAPI, UploadFile, File, HTTPException, status, Form, Header
import httpx
from ultralytics import YOLO
import cv2
import numpy as np
import os
import cloudinary
import cloudinary.uploader
from dotenv import load_dotenv

load_dotenv()

cloudinary.config(
cloud_name = os.getenv('CLOUDINARY_CLOUD_NAME'),
api_key = os.getenv('CLOUDINARY_API_KEY'),
api_secret = os.getenv('CLOUDINARY_API_SECRET')
)

app = FastAPI(
    title="Servicio de Detección de Reciclaje con YOLO - WinBin",
    description="API en Python para procesar imágenes con dos modelos especializados y retornar id_categoria.",
    version="1.1.0"
)

def subir_a_cloudinary(file_content, filename):
    try:
        response = cloudinary.uploader.upload(file_content, public_id=filename)
        return response['secure_url']
    except Exception as e:
        print(f"Error al subir a Cloudinary: {e}")
        return None

try:
    modelo_botellas = YOLO("botellas_best.pt")
    modelo_carton = YOLO("carton2_best.pt")
except Exception as e:
    print(f"Error al cargar los modelos de YOLO: {e}")

SPRINGBOOT_URL = "https://expedited-requisite-mastiff.ngrok-free.dev"

@app.post("/api/ia/analizar")
async def analizar_imagen(
    id_session: int = Form(...), 
    file: UploadFile = File(...),
    authorization: str = Header(...)
    ):


    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="El archivo subido no es una imagen válida.")

    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    imagen = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    url_publica = subir_a_cloudinary(contents, file.filename)

    if not url_publica:
        raise HTTPException(status_code=400, detail="No se pudo subir la imagen.")

    if imagen is None:
        raise HTTPException(status_code=400, detail="No se pudo decodificar la imagen.")

    alto_img, ancho_img, _ = imagen.shape
    area_total_imagen = alto_img * ancho_img
    detecciones = []

    for mod, tipo in [(modelo_botellas, "botella"), (modelo_carton, "carton")]:
        res = mod(imagen, verbose=False)[0]
        for box in res.boxes:
            conf = float(box.conf[0])
            if conf > 0.40: 
                x1, y1, x2, y2 = map(float, box.xyxy[0])
                area = (x2 - x1) * (y2 - y1)
                detecciones.append({
                    "tipo": tipo,
                    "conf": conf,
                    "area": area
                })
    
    
    if not detecciones:
        raise HTTPException(status_code=422, detail="No se detectaron objetos válidos")

    mejor = max(detecciones, key=lambda x: x['conf'])

    porcentaje = (mejor['area'] / area_total_imagen) * 100
    tamano = "pequeño" if porcentaje < 15 else ("mediano" if porcentaje <= 40 else "grande")
 
    if mejor['tipo'] == "botella":
        id_material = 1
        id_categoria = 1 if tamano == "pequeño" else (2 if tamano == "mediano" else 3)
    else:
        id_material = 2
        id_categoria = 4 if tamano == "pequeño" else (5 if tamano == "mediano" else 6)

    datos_para_java = {
        "confianza": mejor['conf'],
        "utlImagen": url_publica,
        "idSession": id_session,
        "idMaterial": id_material,
        "idCategoria": id_categoria
    
    }

    headers = {
        "Authorization": authorization,
        "Content-Type": "application/json"
    }
    
    url_api_java = f"{SPRINGBOOT_URL}/api/registroia/guardar-resultado"
    respuesta_java = {"status_code_java": 500, "info": "Error desconocido"}
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            peticion = await client.post(url_api_java, json=datos_para_java, headers=headers)
            respuesta_java = {
                    "status_code_java": peticion.status_code,
                    "msg": "Resultado enviado a Spring Boot con éxito."
                }
    except Exception as e:
        respuesta_java = {
            "status_code_java": 500,
            "msg": "Java backend no alcanzable: " + str(e),
        }

    return {
        "status": "éxito",
        "objeto_detectado": "Botella de Plástico" if id_material == 1 else "Cartón",
        "acertacion_confianza": round(mejor['conf'] * 100, 2),
        "tamano_calculado": tamano,
        "id_categoria_puntaje": id_categoria,  
        "envio_backend": respuesta_java,
        "id_material": id_material
    }