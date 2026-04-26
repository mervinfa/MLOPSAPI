from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

app = FastAPI()

# 1. Load model dan scaler ke dalam memori aplikasi
model = joblib.load('model_ecommerce_rf.pkl')
scaler_duration = joblib.load('scaler_duration.pkl')
scaler_bounce = joblib.load('scaler_bounce.pkl')

# 2. Mendefinisikan format data yang wajib dikirim oleh user
class DataPengunjung(BaseModel):
    ProductRelated_Duration: float
    BounceRates: float
    Weekend: int
    # Asumsi kolom hasil One-Hot Encoding (sesuaikan dengan nama kolom di datasetmu)
    VisitorType_Other: int 
    VisitorType_Returning_Visitor: int

@app.get("/")
def jalur_utama():
    return {"pesan": "API E-commerce ML sudah menyala dan siap menerima request!"}

@app.post("/prediksi")
def tebak_pembeli(data: DataPengunjung):
    # a. Ubah data yang dikirim user menjadi format tabel (DataFrame)
    df_input = pd.DataFrame([data.dict()])
    
    # b. Lakukan proses scaling yang SAMA PERSIS dengan saat training di Notebook
    df_input['ProductRelated_Duration'] = scaler_duration.transform(df_input[['ProductRelated_Duration']])
    df_input['BounceRates'] = scaler_bounce.transform(df_input[['BounceRates']])
    
    # c. Suruh model menebak
    prediksi = model.predict(df_input)
    
    # d. Kembalikan hasilnya dalam bentuk teks yang mudah dibaca
    hasil_tebakan = "Akan Beli (Revenue = 1)" if prediksi[0] == 1 else "Hanya Melihat-lihat (Revenue = 0)"
    
    return {
        "status": "Sukses",
        "prediksi_model": hasil_tebakan
    }