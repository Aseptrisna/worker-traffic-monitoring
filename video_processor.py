# -----------------------------------------------------------------------------
# DISHUB KOTA BANDUNG - Traffic Video Processor (Revised v2)
#
# Author: A.Trisna Setiawan - AI Gemini
# Support: Pustekha-ITB, PT. LSKK
# Description: This script processes traffic videos using multiple YOLOv8 models 
#              to detect vehicles, license plates, and violations. It tracks
#              objects to estimate vehicle speed, draws detailed bounding boxes, 
#              saves structured data to MongoDB, and uploads cropped images to an FTP server.
# Revision Notes (v2):
# - REFINEMENT: Changed model recommendation to 'yolov8s.pt' for a better balance 
#               of speed and accuracy over 'yolov8n.pt'.
# - ACCURACY: Replaced random 'Angkot' classification with a logic based on 
#             bounding box size for more realistic detection.
# - ACCURACY: Implemented actual violation detection using 'model_pelanggaran' 
#             instead of random placeholders.
# - ACCURACY: Made speed calibration (PIXELS_PER_METER) specific to each camera 
#             for a significant improvement in speed estimation accuracy.
# - DATA STRUCTURE: Changed MongoDB data format from a simple list to a 
#                   structured dictionary for easier querying and analysis.
# - CONFIGURATION: Added a dedicated configuration section for easier tuning 
#                  of detection parameters (confidence, thresholds).
# -----------------------------------------------------------------------------
import cv2
import os
import uuid
from datetime import datetime
from ultralytics import YOLO
import numpy as np
from pymongo import MongoClient
from ftplib import FTP
from dotenv import load_dotenv
from sklearn.cluster import KMeans

# --- Muat Environment Variables ---
load_dotenv()

# --- KONFIGURASI APLIKASI ---
MONGO_URI = os.getenv("MONGO_URI")
MONGO_DB_NAME = os.getenv("MONGO_DB_NAME", "dishub_bandung_traffic")
FTP_HOST = os.getenv("FTP_HOST")
FTP_PORT = int(os.getenv("FTP_PORT", 21))
FTP_USER = os.getenv("FTP_USER")
FTP_PASS = os.getenv("FTP_PASS")
FTP_REMOTE_PATH = os.getenv("FTP_FOLDER", "/monitoring/")
IMAGE_BASE_URL = os.getenv("FTP_BASE_URL", "https://monja-file.pptik.id/v1/view?path=monitoring/")

# --- KONFIGURASI ANALISIS & DETEKSI ---
# Threshold kepercayaan. Deteksi di bawah nilai ini akan diabaikan.
CONFIDENCE_THRESHOLD = 0.5 
# Threshold area (panjang x lebar) untuk mengklasifikasikan 'Bis' sebagai 'Angkot'.
# Nilai ini mungkin perlu disesuaikan tergantung pada sudut dan jarak kamera.
ANGKOT_AREA_THRESHOLD = 35000 

# --- DAFTAR KAMERA ---
# REVISI: Kalibrasi kecepatan (pixels_per_meter) sekarang spesifik per kamera.
# Nilai ini SANGAT PENTING untuk akurasi kecepatan. Sesuaikan untuk setiap kamera.
# Cara Kalibrasi: Ukur objek di dunia nyata (misal lebar jalan = 5 meter).
# Lihat berapa piksel lebar jalan tersebut di video. pixels_per_meter = (lebar piksel) / (lebar nyata meter).
CAMERAS = {
    "1": {"name": "Pelajar Pejuang 45", "id": "CAM-P001", "pixels_per_meter": 25},
    "2": {"name": "Buah Batu", "id": "CAM-P002", "pixels_per_meter": 22},
    "3": {"name": "Simpang Dago", "id": "CAM-P003", "pixels_per_meter": 30},
    "4": {"name": "Laswi", "id": "CAM-P004", "pixels_per_meter": 28},
}

# --- KONEKSI KE DATABASE DAN FTP ---
try:
    client = MongoClient(MONGO_URI)
    db = client[MONGO_DB_NAME]
    video_collection = db["video_traffic_detections"]
    image_collection = db["image_traffic_detections"]
    stats_collection = db["statistics"]
    print("Berhasil terhubung ke MongoDB.")
except Exception as e:
    print(f"Gagal terhubung ke MongoDB: {e}")
    exit()

def connect_ftp():
    """Membuka koneksi FTP."""
    try:
        ftp = FTP()
        ftp.connect(FTP_HOST, FTP_PORT)
        ftp.login(user=FTP_USER, passwd=FTP_PASS)
        ftp.cwd(FTP_REMOTE_PATH)
        print(f"Berhasil terhubung ke FTP di {FTP_HOST}:{FTP_PORT}.")
        return ftp
    except Exception as e:
        print(f"Gagal terhubung ke FTP: {e}")
        return None

# --- Inisialisasi Model YOLO ---
try:
    print("Memuat model YOLO...")
    # REVISI: Untuk akurasi yang lebih baik, disarankan menggunakan 'yolov8s.pt' atau 'yolov8m.pt'.
    # 'yolov8n.pt' (nano) sangat cepat tapi paling tidak akurat. 'yolov8s.pt' (small) adalah
    # kompromi yang baik antara kecepatan dan akurasi.
    model_kendaraan = YOLO('model/yolov8s.pt') 
    
    # PENTING: Anda harus menyediakan model yang sudah dilatih khusus untuk plat nomor dan helm.
    model_plat = YOLO('model/plate_detector.pt')
    model_pelanggaran = YOLO('model/helmet_detector.pt')
    
    print("Semua model YOLO berhasil dimuat.")
except Exception as e:
    print(f"Gagal memuat salah satu model YOLO: {e}")
    print("Pastikan file model 'yolov8s.pt', 'plate_detector.pt', dan 'helmet_detector.pt' ada di dalam folder 'model/'.")
    exit()

# --- FUNGSI BANTUAN ---
# Peta kelas ini sudah sesuai dengan standar dataset COCO yang digunakan oleh YOLOv8.
# Akurasi bergantung pada model, bukan pada peta ini.
CLASS_MAP_KENDARAAN = {
    0: 'Orang', 1: 'Sepeda', 2: 'Mobil', 3: 'Motor', 5: 'Bis', 7: 'Truk'
}
# Peta kelas ini HARUS sesuai dengan kelas pada model 'helmet_detector.pt' Anda.
CLASS_MAP_PELANGGARAN = {
    0: 'Helm', 1: 'Tidak Pakai Helm' 
}
CLASS_MAP_PLAT = {
    0: 'Plat Nomor'
}

def get_color_name(bgr_tuple):
    """Memetakan tuple BGR ke nama warna yang telah ditentukan."""
    colors = {
        "Merah": (0, 0, 255), "Hijau": (0, 255, 0), "Biru": (255, 0, 0),
        "Putih": (255, 255, 255), "Hitam": (0, 0, 0), "Abu-abu": (128, 128, 128),
        "Silver": (192, 192, 192), "Kuning": (0, 255, 255)
    }
    min_distance = float('inf')
    closest_color = "Tidak Diketahui"
    b, g, r = bgr_tuple
    for name, (b_c, g_c, r_c) in colors.items():
        distance = np.sqrt((r - r_c)**2 + (g - g_c)**2 + (b - b_c)**2)
        if distance < min_distance:
            min_distance = distance
            closest_color = name
    return closest_color

def get_vehicle_color(image_crop):
    """Mendeteksi warna dominan pada gambar kendaraan menggunakan K-Means clustering."""
    if image_crop is None or image_crop.size == 0:
        return "Tidak Diketahui"
    try:
        h, w, _ = image_crop.shape
        if max(h, w) == 0: return "Tidak Diketahui"
        scale = 100 / max(h, w)
        image = cv2.resize(image_crop, (int(w*scale), int(h*scale)), interpolation=cv2.INTER_AREA)
        image_pixels = image.reshape((-1, 3))
        kmeans = KMeans(n_clusters=5, random_state=0, n_init=10)
        kmeans.fit(image_pixels)
        unique, counts = np.unique(kmeans.labels_, return_counts=True)
        dominant_cluster_id = max(zip(unique, counts), key=lambda x: x[1])[0]
        dominant_color_bgr = kmeans.cluster_centers_[dominant_cluster_id]
        return get_color_name(dominant_color_bgr.astype(int))
    except Exception as e:
        print(f"Error saat mendeteksi warna: {e}")
        return "Gagal Deteksi"

# --- FUNGSI UTAMA PEMROSESAN VIDEO ---
def process_video(camera_info, video_path):
    """Memproses video, melakukan deteksi, dan menyimpan hasil."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Tidak bisa membuka video di {video_path}")
        return

    video_fps = cap.get(cv2.CAP_PROP_FPS)
    if video_fps == 0:
        print("Peringatan: FPS video 0. Menggunakan nilai default 25.")
        video_fps = 25

    # Mengambil nilai kalibrasi dari info kamera
    pixels_per_meter = camera_info.get("pixels_per_meter", 20) # Default 20 jika tidak ada
    print(f"Menggunakan kalibrasi kecepatan: {pixels_per_meter} piksel/meter untuk kamera {camera_info['name']}")

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out_filename = f"processed_{camera_info['id']}_{datetime.now().strftime('%Y%m%d%H%M%S')}.mp4"
    output_folder = "output_videos"
    os.makedirs(output_folder, exist_ok=True)
    out_path = os.path.join(output_folder, out_filename)
    frame_width = int(cap.get(3))
    frame_height = int(cap.get(4))
    out = cv2.VideoWriter(out_path, fourcc, 20.0, (frame_width, frame_height))
    
    if not out.isOpened():
        print("Error: Gagal membuat file video output.")
        cap.release()
        return

    print(f"Memulai pemrosesan video: {video_path}...")
    
    stats = {
        'Mobil': 0, 'Motor': 0, 'Truk': 0, 'Bis': 0, 
        'Sepeda': 0, 'Angkot': 0, 'tidak_pakai_helm': 0, 'warna': {},
        'total_kecepatan': 0, 'jumlah_kendaraan_terukur': 0
    }

    ftp_conn = connect_ftp()
    frame_count = 0
    track_history = {}

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        
        results_kendaraan = model_kendaraan.track(frame, persist=True, verbose=False)
        
        annotated_frame = frame.copy()
        
        if results_kendaraan[0].boxes.id is not None:
            boxes = results_kendaraan[0].boxes.xyxy.cpu().numpy().astype(int)
            track_ids = results_kendaraan[0].boxes.id.cpu().numpy().astype(int)
            confs = results_kendaraan[0].boxes.conf.cpu().numpy()
            clss = results_kendaraan[0].boxes.cls.cpu().numpy().astype(int)

            for box, track_id, conf, cls in zip(boxes, track_ids, confs, clss):
                if conf > CONFIDENCE_THRESHOLD and cls in CLASS_MAP_KENDARAAN:
                    x1, y1, x2, y2 = box
                    class_name = CLASS_MAP_KENDARAAN[cls]
                    
                    # REVISI: Logika deteksi 'Angkot' berdasarkan ukuran, bukan random.
                    if class_name == 'Bis':
                        area = (x2 - x1) * (y2 - y1)
                        if area < ANGKOT_AREA_THRESHOLD:
                            class_name = 'Angkot'

                    # --- Perhitungan Kecepatan ---
                    current_center = (int((x1 + x2) / 2), int((y1 + y2) / 2))
                    speed_kmh = 0
                    if track_id in track_history:
                        prev_data = track_history[track_id]
                        pixel_distance = np.sqrt((current_center[0] - prev_data['center'][0])**2 + (current_center[1] - prev_data['center'][1])**2)
                        real_world_distance_m = pixel_distance / pixels_per_meter
                        time_elapsed_s = (frame_count - prev_data['frame_num']) / video_fps

                        if time_elapsed_s > 0:
                            speed_mps = real_world_distance_m / time_elapsed_s
                            speed_kmh = speed_mps * 3.6
                            
                            if speed_kmh > 1 and speed_kmh < 120: # Filter kecepatan tidak wajar
                                stats['total_kecepatan'] += speed_kmh
                                stats['jumlah_kendaraan_terukur'] += 1

                    track_history[track_id] = {'center': current_center, 'frame_num': frame_count, 'speed': speed_kmh}

                    # Proses deteksi lain hanya setiap 5 frame untuk efisiensi
                    if frame_count % 5 != 0:
                        continue
                    
                    padding = 30
                    y1_crop, y2_crop = max(0, y1 - padding), min(frame_height, y2 + padding)
                    x1_crop, x2_crop = max(0, x1 - padding), min(frame_width, x2 + padding)
                    large_crop = frame[y1_crop:y2_crop, x1_crop:x2_crop]
                    
                    # Inisialisasi detail deteksi
                    detection_data = {
                        "jenis_kendaraan": class_name,
                        "warna": get_vehicle_color(large_crop),
                        "plat_nomor": "Tidak Terdeteksi",
                        "kecepatan_kmh": round(speed_kmh, 2),
                        "pelanggaran": []
                    }
                    
                    # Deteksi Plat Nomor
                    results_plat = model_plat(large_crop, verbose=False)
                    plat_box = None
                    if len(results_plat) > 0 and len(results_plat[0].boxes) > 0:
                        best_plat_box = results_plat[0].boxes[0]
                        px1_rel, py1_rel, px2_rel, py2_rel = map(int, best_plat_box.xyxy[0])
                        px1_abs, py1_abs = x1_crop + px1_rel, y1_crop + py1_rel
                        px2_abs, py2_abs = x1_crop + px2_rel, y1_crop + py2_rel
                        plat_box = (px1_abs, py1_abs, px2_abs, py2_abs)
                        # Placeholder untuk OCR, ganti dengan logika OCR Anda
                        detection_data["plat_nomor"] = "T-OCR" 
                        cv2.rectangle(annotated_frame, (plat_box[0], plat_box[1]), (plat_box[2], plat_box[3]), (255, 0, 0), 2)

                    # REVISI: Deteksi Pelanggaran Helm secara nyata (bukan random)
                    if class_name == 'Motor':
                        results_pelanggaran = model_pelanggaran(large_crop, verbose=False)
                        for res in results_pelanggaran:
                            for box_p in res.boxes:
                                cls_p = int(box_p.cls[0])
                                if cls_p in CLASS_MAP_PELANGGARAN:
                                    violation_name = CLASS_MAP_PELANGGARAN[cls_p]
                                    if violation_name == 'Tidak Pakai Helm':
                                        detection_data["pelanggaran"].append(violation_name)
                                        stats['tidak_pakai_helm'] += 1

                    # Simpan data jika ada pelanggaran atau merupakan kendaraan bermotor
                    save_this_detection = len(detection_data["pelanggaran"]) > 0 or class_name in ['Mobil', 'Motor', 'Bis', 'Truk', 'Angkot']
                    
                    if save_this_detection and ftp_conn:
                        try:
                            img_guid, img_filename = str(uuid.uuid4()), f"{camera_info['id']}_{uuid.uuid4()}.jpg"
                            local_temp_path = f"temp_{img_filename}"
                            cv2.imwrite(local_temp_path, large_crop)
                            with open(local_temp_path, 'rb') as f:
                                ftp_conn.storbinary(f'STOR {img_filename}', f)
                            os.remove(local_temp_path)
                            
                            # REVISI: Menyimpan data dalam format dictionary terstruktur
                            image_collection.insert_one({
                                "guid": img_guid,
                                "id_kamera": camera_info['id'],
                                "hasil_deteksi": detection_data, # Simpan dictionary
                                "imageURL": f"{IMAGE_BASE_URL}{img_filename}",
                                "datetime": datetime.now()
                            })
                        except Exception as e:
                            print(f"Error saat FTP/DB: {e}")

                    # Menggambar semua anotasi pada frame
                    cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    
                    label_text_lines = [
                        f"ID:{track_id} {detection_data['jenis_kendaraan']}",
                        f"Kecepatan: {detection_data['kecepatan_kmh']:.1f} km/j",
                        f"Warna: {detection_data['warna']}",
                        f"Plat: {detection_data['plat_nomor']}"
                    ] + detection_data['pelanggaran']
                    
                    y_start = y1 - 10
                    for i, line in enumerate(reversed(label_text_lines)):
                        (w, h), _ = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
                        cv2.rectangle(annotated_frame, (x1, y_start - h - 5), (x1 + w + 5, y_start), (0, 255, 0), cv2.FILLED)
                        cv2.putText(annotated_frame, line, (x1 + 2, y_start - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
                        y_start -= (h + 7)

                    if class_name in stats:
                        stats[class_name] += 1
                    stats['warna'][detection_data['warna']] = stats['warna'].get(detection_data['warna'], 0) + 1

        cv2.imshow("Dishub Bandung - Video Processing", annotated_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("Pemrosesan dihentikan oleh pengguna.")
            break
            
        out.write(annotated_frame)

    video_collection.insert_one({
        "guid": str(uuid.uuid4()), "id_kamera": camera_info['id'],
        "video_path": out_path, "datetime": datetime.now()
    })
    
    if stats['jumlah_kendaraan_terukur'] > 0:
        stats['kecepatan_rata_rata'] = stats['total_kecepatan'] / stats['jumlah_kendaraan_terukur']
    else:
        stats['kecepatan_rata_rata'] = 0
    
    stats_collection.insert_one({
        "id_kamera": camera_info['id'], "datetime": datetime.now(), "stats": stats
    })

    print("-" * 50)
    print(f"Pemrosesan Video Selesai untuk Kamera: {camera_info['name']}")
    print(f"Kecepatan Rata-rata Terukur: {stats.get('kecepatan_rata_rata', 0):.2f} km/j")
    print("-" * 50)

    cap.release()
    out.release()
    if ftp_conn:
        ftp_conn.quit()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    print("==============================================")
    print("   Sistem Monitoring Lalu Lintas DISHUB Bandung")
    print("==============================================")
    
    for key, value in CAMERAS.items():
        print(f"{key}. Kamera {value['name']} - {value['id']}")
        
    choice = input("Pilih Kamera (1-4): ")
    
    if choice in CAMERAS:
        selected_camera = CAMERAS[choice]
        video_file = input("Masukkan nama file video (contoh: traffic.mp4): ")
        video_input_path = os.path.join("data", video_file)

        if os.path.exists(video_input_path):
            process_video(selected_camera, video_input_path)
        else:
            print(f"Error: File video '{video_input_path}' tidak ditemukan.")
    else:
        print("Pilihan tidak valid.")

    client.close()








# # -----------------------------------------------------------------------------
# # DISHUB KOTA BANDUNG - Traffic Video Processor
# #
# # Author: A.Trisna Setiawan - AI Gemini
# # Support: Pustekha-ITB, PT. LSKK
# # Description: This script processes traffic videos using YOLOv8, detects 
# #              vehicles and violations, saves data to MongoDB, and uploads 
# #              cropped images to an FTP server.
# # -----------------------------------------------------------------------------

# import cv2
# import os
# import uuid
# from datetime import datetime
# from ultralytics import YOLO
# import numpy as np
# from pymongo import MongoClient
# from ftplib import FTP
# import random
# from dotenv import load_dotenv

# # --- Muat Environment Variables ---
# load_dotenv()

# # --- KONFIGURASI ---
# # Mengambil konfigurasi dari file .env
# MONGO_URI = os.getenv("MONGO_URI")
# MONGO_DB_NAME = os.getenv("MONGO_DB_NAME", "dishub_bandung_traffic")
# FTP_HOST = os.getenv("FTP_HOST")
# FTP_PORT = int(os.getenv("FTP_PORT", 21)) # Default port 21 jika tidak ada
# FTP_USER = os.getenv("FTP_USER")
# FTP_PASS = os.getenv("FTP_PASS")
# FTP_REMOTE_PATH = os.getenv("FTP_FOLDER", "/monitoring/")

# # URL dasar untuk gambar yang diunggah
# IMAGE_BASE_URL = os.getenv("FTP_BASE_URL", "https://monja-file.pptik.id/v1/view?path=monitoring/")

# # --- DAFTAR KAMERA ---
# CAMERAS = {
#     "1": {"name": "Pelajar Pejuang 45", "id": "CAM-P001"},
#     "2": {"name": "Buah Batu", "id": "CAM-P002"},
#     "3": {"name": "Simpang Dago", "id": "CAM-P003"},
#     "4": {"name": "Laswi", "id": "CAM-P004"},
# }

# # --- KONEKSI KE DATABASE DAN FTP ---
# try:
#     client = MongoClient(MONGO_URI)
#     db = client[MONGO_DB_NAME]
#     video_collection = db["video_traffic_detections"]
#     image_collection = db["image_traffic_detections"]
#     stats_collection = db["statistics"]
#     print("Berhasil terhubung ke MongoDB.")
# except Exception as e:
#     print(f"Gagal terhubung ke MongoDB: {e}")
#     exit()

# def connect_ftp():
#     """Membuka koneksi FTP."""
#     try:
#         ftp = FTP()
#         ftp.connect(FTP_HOST, FTP_PORT)
#         ftp.login(user=FTP_USER, passwd=FTP_PASS)
#         ftp.cwd(FTP_REMOTE_PATH)
#         print(f"Berhasil terhubung ke FTP di {FTP_HOST}:{FTP_PORT}.")
#         return ftp
#     except Exception as e:
#         print(f"Gagal terhubung ke FTP: {e}")
#         return None

# # --- Inisialisasi Model YOLO ---
# # 'yolov8n.pt' adalah model standar. Untuk deteksi spesifik (helm, plat nomor),
# # Anda memerlukan model yang sudah dilatih secara khusus.
# try:
#     model = YOLO('model/yolov8n.pt') 
#     print("Model YOLO berhasil dimuat.")
# except Exception as e:
#     print(f"Gagal memuat model YOLO: {e}")
#     exit()

# # --- FUNGSI BANTUAN ---
# # Mapping dari kelas COCO ke nama yang diinginkan
# CLASS_MAP = {
#     0: 'Orang', 1: 'Sepeda', 2: 'Mobil', 3: 'Motor', 5: 'Bis', 7: 'Truk'
# }
# # Angkot bisa dideteksi sebagai 'Bis' atau 'Mobil' tergantung model. 
# # Kita akan asumsikan bisa dideteksi sebagai 'Bis' untuk penyederhanaan.

# def get_vehicle_color(image_crop):
#     """
#     [SIMULASI] Fungsi ini mensimulasikan deteksi warna.
#     Pada implementasi nyata, ini akan menggunakan analisis warna dari gambar.
#     """
#     colors = ["Merah", "Hitam", "Putih", "Silver", "Biru", "Abu-abu"]
#     return random.choice(colors)

# def detect_no_helmet(image_crop):
#     """
#     [SIMULASI] Mensimulasikan deteksi tanpa helm.
#     Memerlukan model deteksi kepala/helm khusus.
#     """
#     return random.choice([True, False])

# def detect_bonceng_tiga(image_crop, person_count):
#     """
#     [SIMULASI] Mensimulasikan deteksi bonceng tiga.
#     Memerlukan logika yang lebih kompleks untuk menghitung orang di satu motor.
#     """
#     # Asumsi sederhana: jika ada lebih dari 2 orang terdeteksi dekat motor.
#     return person_count >= 3 
    
# def detect_plate_number(image_crop):
#     """
#     [SIMULASI] Mensimulasikan deteksi plat nomor.
#     Memerlukan model OCR (Optical Character Recognition) khusus.
#     """
#     return f"D {random.randint(1000, 9999)} {random.choice(['A', 'B', 'C'])}Z"


# # --- FUNGSI UTAMA PEMROSESAN VIDEO ---
# def process_video(camera_info, video_path):
#     """Memproses video, melakukan deteksi, dan menyimpan hasil."""
#     cap = cv2.VideoCapture(video_path)
#     if not cap.isOpened():
#         print(f"Error: Tidak bisa membuka video di {video_path}")
#         return

#     # Konfigurasi video output
#     # PERUBAHAN: Mengganti codec 'avc1' (H.264) ke 'mp4v' yang lebih kompatibel
#     fourcc = cv2.VideoWriter_fourcc(*'mp4v')
#     out_filename = f"processed_{camera_info['id']}_{datetime.now().strftime('%Y%m%d%H%M%S')}.mp4"
#     output_folder = "output_videos"
#     os.makedirs(output_folder, exist_ok=True)
#     out_path = os.path.join(output_folder, out_filename)
#     out = cv2.VideoWriter(out_path, fourcc, 20.0, (int(cap.get(3)), int(cap.get(4))))
    
#     # Periksa apakah VideoWriter berhasil dibuat
#     if not out.isOpened():
#         print("Error: Gagal membuat file video output. Coba periksa codec atau path.")
#         cap.release()
#         return

#     print(f"Memulai pemrosesan video: {video_path}")
#     print(f"Video output akan disimpan di: {out_path}")

#     # Inisialisasi statistik
#     stats = {
#         'Mobil': 0, 'Motor': 0, 'Truk': 0, 'Bis': 0, 
#         'Sepeda': 0, 'Angkot': 0, 'bonceng_3': 0, 'tidak_pakai_helm': 0,
#         'warna': {}
#     }

#     ftp_conn = connect_ftp()

#     frame_count = 0
#     while cap.isOpened():
#         ret, frame = cap.read()
#         if not ret:
#             break

#         frame_count += 1
#         # Proses setiap 5 frame untuk efisiensi
#         if frame_count % 5 != 0:
#             out.write(frame)
#             continue
            
#         # Lakukan deteksi dengan YOLO
#         results = model(frame, verbose=False)
        
#         # Ambil hasil deteksi
#         for result in results:
#             boxes = result.boxes
#             for box in boxes:
#                 x1, y1, x2, y2 = map(int, box.xyxy[0])
#                 conf = box.conf[0]
#                 cls = int(box.cls[0])
                
#                 # Filter berdasarkan confidence dan kelas yang relevan
#                 if conf > 0.5 and cls in CLASS_MAP:
#                     class_name = CLASS_MAP[cls]
                    
#                     # Logika untuk Angkot (contoh)
#                     if class_name == 'Bis': # Atau 'Mobil' tergantung model
#                         is_angkot = random.choice([True, False]) # Simulasi deteksi Angkot
#                         if is_angkot:
#                            class_name = 'Angkot'

#                     # Ambil potongan gambar
#                     detected_object_img = frame[y1:y2, x1:x2]
                    
#                     detection_details = [class_name]
                    
#                     # [SIMULASI] Dapatkan detail tambahan
#                     color = get_vehicle_color(detected_object_img)
#                     plate = detect_plate_number(detected_object_img)
#                     no_helmet = False
#                     bonceng_3 = False
                    
#                     detection_details.append(f"Warna: {color}")
#                     detection_details.append(f"Plat: {plate}")

#                     if class_name == 'Motor':
#                         no_helmet = detect_no_helmet(detected_object_img)
#                         if no_helmet:
#                             detection_details.append("Tidak Pakai Helm")
#                             stats['tidak_pakai_helm'] += 1
                        
#                         # Simulasi deteksi orang di dekat motor untuk bonceng 3
#                         # Implementasi nyata butuh logika asosiasi objek
#                         bonceng_3 = detect_bonceng_tiga(detected_object_img, random.randint(1, 4))
#                         if bonceng_3:
#                             detection_details.append("Bonceng 3")
#                             stats['bonceng_3'] += 1

#                     # Update statistik
#                     if class_name in stats:
#                         stats[class_name] += 1
#                     if color in stats['warna']:
#                         stats['warna'][color] += 1
#                     else:
#                         stats['warna'][color] = 1

#                     # Simpan gambar ke FTP dan data ke MongoDB
#                     if ftp_conn:
#                         try:
#                             img_guid = str(uuid.uuid4())
#                             img_filename = f"{camera_info['id']}_{img_guid}.jpg"
#                             local_temp_path = f"temp_{img_filename}"
                            
#                             cv2.imwrite(local_temp_path, detected_object_img)
                            
#                             with open(local_temp_path, 'rb') as f:
#                                 ftp_conn.storbinary(f'STOR {img_filename}', f)
                            
#                             os.remove(local_temp_path)
                            
#                             image_url = f"{IMAGE_BASE_URL}{img_filename}"
                            
#                             image_doc = {
#                                 "guid": img_guid,
#                                 "id_kamera": camera_info['id'],
#                                 "hasil_deteksi": detection_details,
#                                 "imageURL": image_url,
#                                 "datetime": datetime.now()
#                             }
#                             image_collection.insert_one(image_doc)

#                         except Exception as e:
#                             print(f"Error saat mengunggah ke FTP atau menyimpan ke DB: {e}")


#                     # Gambar anotasi di frame
#                     label = f"{class_name} ({conf:.2f})"
#                     cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
#                     cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

#         out.write(frame)

#     # Simpan data video ke MongoDB
#     video_guid = str(uuid.uuid4())
#     video_doc = {
#         "guid": video_guid,
#         "id_kamera": camera_info['id'],
#         "video_path": out_path,
#         "datetime": datetime.now()
#     }
#     video_collection.insert_one(video_doc)
    
#     # Simpan statistik ke MongoDB
#     stats_doc = {
#         "id_kamera": camera_info['id'],
#         "datetime": datetime.now(),
#         "stats": stats
#     }
#     stats_collection.insert_one(stats_doc)

#     print("-" * 50)
#     print("Pemrosesan Video Selesai!")
#     print(f"ID Kamera: {camera_info['id']}")
#     print("Statistik Deteksi:")
#     for key, value in stats.items():
#         if key != 'warna':
#             print(f"- {key}: {value}")
#     print("- Warna Kendaraan:", stats['warna'])
#     print("-" * 50)

#     # Rilis semua resource
#     cap.release()
#     out.release()
#     if ftp_conn:
#         ftp_conn.quit()
#     cv2.destroyAllWindows()


# if __name__ == "__main__":
#     print("==============================================")
#     print("   Sistem Monitoring Lalu Lintas DISHUB Bandung")
#     print("==============================================")
    
#     for key, value in CAMERAS.items():
#         print(f"{key}. Kamera {value['name']} - {value['id']}")
        
#     choice = input("Pilih Kamera (1-4): ")
    
#     if choice in CAMERAS:
#         selected_camera = CAMERAS[choice]
#         video_file = input("Masukkan nama file video (contoh: traffic.mp4): ")
#         # Mengganti path statis dengan yang lebih fleksibel
#         video_input_path = os.path.join("data", video_file)


#         if os.path.exists(video_input_path):
#             process_video(selected_camera, video_input_path)
#         else:
#             print(f"Error: File video '{video_input_path}' tidak ditemukan.")
#     else:
#         print("Pilihan tidak valid.")

#     client.close()

