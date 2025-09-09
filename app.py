# -----------------------------------------------------------------------------
# DISHUB KOTA BANDUNG - Traffic Monitoring Dashboard
#
# Author: A.Trisna Setiawan - AI Gemini
# Support: Pustekha-ITB, PT. LSKK
# Description: A Flask web application to display traffic analysis results.
# Version: 3.3 (UI & Autoplay Enhancement)
# Revision Notes (v3.3):
# - UI LAYOUT: Restructured the main content area to feature the video
#              prominently alongside key statistics for a cleaner look.
# - AUTOPLAY: Re-introduced a Python helper function (`get_youtube_embed_url`)
#             to automatically add `autoplay=1&mute=1` parameters to any
#             YouTube URL from the database, ensuring reliable autoplay.
# - STYLING: Improved card aesthetics and spacing for better readability.
# -----------------------------------------------------------------------------

from flask import Flask, render_template_string, jsonify, send_from_directory, request, Response, send_file
from pymongo import MongoClient
import os
import json
import datetime
from dotenv import load_dotenv
from urllib.parse import urlparse, parse_qs # Diperlukan untuk memproses URL YouTube

# --- Muat Environment Variables ---
load_dotenv()

# --- KONFIGURASI ---
MONGO_URI = os.getenv("MONGO_URI")
MONGO_DB_NAME = os.getenv("MONGO_DB_NAME", "dishub_bandung_traffic")

# --- DAFTAR KAMERA (Harus sama dengan di skrip prosesor) ---
CAMERAS = {
    "CAM-P001": " Bandar Lampung - Underpass UNILA",
    "CAM-P002": "Buah Batu",
    "CAM-P003": "Simpang Dago",
    "CAM-P004": "Laswi",
}

app = Flask(__name__)

# --- CONTEXT PROCESSOR ---
@app.context_processor
def inject_current_year():
    """Menyediakan tahun saat ini ke semua template."""
    return {'current_year': datetime.datetime.now().year}

# --- KONEKSI KE DATABASE ---
try:
    client = MongoClient(MONGO_URI)
    db = client[MONGO_DB_NAME]
    video_collection = db["video_traffic_detections"]
    image_collection = db["image_traffic_detections"]
    stats_collection = db["statistics"]
    print("Berhasil terhubung ke MongoDB untuk Web App.")
except Exception as e:
    print(f"Gagal terhubung ke MongoDB: {e}")
    exit()

# --- FUNGSI HELPER UNTUK AUTOPLAY YOUTUBE ---
def get_youtube_embed_url(url):
    """
    Memastikan URL YouTube dalam format embed dan menambahkan parameter
    untuk autoplay, mute, dan loop agar berfungsi di browser modern.
    """
    if not url:
        return None

    video_id = None
    try:
        # Mengurai berbagai format URL untuk mendapatkan ID video
        parsed_url = urlparse(url)
        if "youtube.com" in parsed_url.hostname:
            if parsed_url.path == "/watch":
                video_id = parse_qs(parsed_url.query).get("v", [None])[0]
            elif parsed_url.path.startswith("/embed/"):
                video_id = parsed_url.path.split("/")[2]
        elif "youtu.be" in parsed_url.hostname:
            video_id = parsed_url.path[1:]

        if video_id:
            # Membuat URL embed baru dengan parameter yang diperlukan
            # mute=1 sangat penting untuk autoplay
            return f"https://www.youtube.com/embed/{video_id}?autoplay=1&mute=1&loop=1&playlist={video_id}&controls=1"
    except Exception:
        return url # Jika gagal parse, kembalikan URL asli

    return url # Jika tidak ada video_id yang ditemukan

# --- HTML TEMPLATE (UI Telah Disesuaikan) ---
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="id" class="dark">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Dashboard Monitoring Lalu Lintas - DISHUB Kota Bandung</title>
    <script src="https://cdn.tailwindcss.com"></script>
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <script src="https://cdn.jsdelivr.net/npm/chartjs-adapter-date-fns"></script>
    <link rel="preconnect" href="https://rsms.me/">
    <link rel="stylesheet" href="https://rsms.me/inter/inter.css">
    <style>
        :root {
            --bg-primary: #0F172A; /* slate-900 */
            --bg-secondary: #1E293B; /* slate-800 */
            --bg-card: #1E293B; /* slate-800 */
            --text-primary: #F1F5F9; /* slate-100 */
            --text-secondary: #94A3B8; /* slate-400 */
            --border-color: #334155; /* slate-700 */
            --accent-color: #38BDF8; /* sky-400 */
        }
        html { scroll-behavior: smooth; }
        body {
            font-family: 'Inter', sans-serif;
            background-color: var(--bg-primary);
            color: var(--text-primary);
        }
        .card {
            background-color: var(--bg-card);
            border: 1px solid var(--border-color);
        }
        .header {
            background-color: rgba(15, 23, 42, 0.8);
            backdrop-filter: blur(10px);
            border-bottom: 1px solid var(--border-color);
        }
        /* Custom scrollbar */
        ::-webkit-scrollbar { width: 8px; }
        ::-webkit-scrollbar-track { background: var(--bg-secondary); }
        ::-webkit-scrollbar-thumb { background: #475569; border-radius: 4px; }
        ::-webkit-scrollbar-thumb:hover { background: #5a6a82; }
        
        /* Modal styles */
        .modal-enter { opacity: 0; }
        .modal-enter-active { opacity: 1; transition: opacity 200ms ease-out; }
        .modal-leave { opacity: 1; }
        .modal-leave-active { opacity: 0; transition: opacity 200ms ease-in; }
        .modal-content-enter { opacity: 0; transform: scale(0.95); }
        .modal-content-enter-active { opacity: 1; transform: scale(1); transition: all 200ms ease-out; }
        .modal-content-leave { opacity: 1; transform: scale(1); }
        .modal-content-leave-active { opacity: 0; transform: scale(0.95); transition: all 200ms ease-in; }

        /* Style untuk video responsif 16:9 */
        .aspect-video {
            position: relative;
            width: 100%;
            padding-bottom: 56.25%; /* 16:9 ratio */
            height: 0;
        }
        .aspect-video iframe {
            position: absolute;
            top: 0;
            left: 0;
            width: 100%;
            height: 100%;
        }
    </style>
    <script>
        if (localStorage.getItem('theme') === 'dark' || (!('theme' in localStorage) && window.matchMedia('(prefers-color-scheme: dark)').matches)) {
          document.documentElement.classList.add('dark')
        } else {
          document.documentElement.classList.remove('dark')
        }
    </script>
</head>
<body class="min-h-screen antialiased">
    <header class="header shadow-lg p-4 sticky top-0 z-50">
        <div class="container mx-auto flex justify-between items-center">
            <div class="flex items-center gap-3">
                <img src="/static/image/logo.png" alt="Logo DISHUB" class="h-10 w-auto">
                <h1 class="text-xl md:text-2xl font-bold text-slate-100">
                    <span class="text-sky-400">DISHUB</span> KOTA BANDUNG
                </h1>
            </div>
            <nav>
                <a href="/" class="text-slate-300 hover:text-sky-400 px-3 py-2 rounded-md text-sm font-medium transition-colors">Dashboard Utama</a>
            </nav>
        </div>
    </header>

    <main class="container mx-auto p-4 md:p-6 lg:p-8">
        {% if not selected_camera %}
            <div class="text-center mb-8 md:mb-12">
                <h2 class="text-3xl md:text-4xl font-bold mb-2">Dashboard Monitoring Lalu Lintas</h2>
                <p class="text-lg text-slate-400">Pilih titik kamera untuk melihat detail analisis secara real-time.</p>
            </div>
            <div class="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-6">
                {% for cam_id, cam_name in cameras.items() %}
                <a href="/camera/{{ cam_id }}" class="card rounded-xl shadow-lg p-6 text-center group transform hover:-translate-y-2 border-2 border-transparent hover:border-sky-500 transition-all duration-300">
                    <div class="flex justify-center items-center mx-auto mb-4 h-16 w-16 bg-slate-700 group-hover:bg-sky-500 rounded-full transition-colors duration-300">
                        <svg xmlns="http://www.w3.org/2000/svg" class="h-8 w-8 text-sky-300 group-hover:text-white" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2">
                            <path stroke-linecap="round" stroke-linejoin="round" d="M15 10l4.553-2.276A1 1 0 0121 8.618v6.764a1 1 0 01-1.447.894L15 14M5 18h8a2 2 0 002-2V8a2 2 0 00-2-2H5a2 2 0 00-2 2v8a2 2 0 002 2z" />
                        </svg>
                    </div>
                    <h3 class="text-lg font-semibold mb-1 text-slate-100">{{ cam_name }}</h3>
                    <p class="text-sm text-slate-400 font-mono">{{ cam_id }}</p>
                </a>
                {% endfor %}
            </div>
        {% else %}
            <div class="mb-8">
                <a href="/" class="text-sky-400 hover:text-sky-300 mb-4 inline-flex items-center gap-2 transition-colors">
                    <svg xmlns="http://www.w3.org/2000/svg" class="h-5 w-5" viewBox="0 0 20 20" fill="currentColor"><path fill-rule="evenodd" d="M12.707 5.293a1 1 0 010 1.414L9.414 10l3.293 3.293a1 1 0 01-1.414 1.414l-4-4a1 1 0 010-1.414l4-4a1 1 0 011.414 0z" clip-rule="evenodd" /></svg>
                    Kembali ke Dashboard
                </a>
                <h2 class="text-3xl md:text-4xl font-bold">Detail Kamera: <span class="text-sky-400">{{ selected_camera.name }}</span></h2>
                <p class="text-slate-400 font-mono mt-1">{{ selected_camera.id }}</p>
            </div>

            <div class="grid grid-cols-1 lg:grid-cols-3 gap-8 mb-8">
                <div class="lg:col-span-2">
                    <div class="card rounded-xl shadow-lg p-4 sm:p-6 h-full">
                        <h3 class="text-xl font-semibold mb-4">Video Hasil Proses Terbaru</h3>
                        {% if youtube_embed_url %}
                            <div class="aspect-video rounded-lg overflow-hidden">
                                <iframe src="{{ youtube_embed_url }}"
                                        title="YouTube video player"
                                        frameborder="0"
                                        allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture"
                                        allowfullscreen>
                                </iframe>
                            </div>
                        {% else %}
                            <div class="h-full flex flex-col items-center justify-center text-center text-slate-500 p-8 border-2 border-dashed border-slate-700 rounded-lg">
                                <svg class="h-12 w-12 text-slate-600 mb-4" xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke-width="1.5" stroke="currentColor"><path stroke-linecap="round" stroke-linejoin="round" d="M15.75 10.5l4.72-4.72a.75.75 0 011.28.53v11.38a.75.75 0 01-1.28.53l-4.72-4.72M4.5 18.75h9a2.25 2.25 0 002.25-2.25v-9a2.25 2.25 0 00-2.25-2.25h-9A2.25 2.25 0 002.25 7.5v9A2.25 2.25 0 004.5 18.75z" /></svg>
                                <h4 class="text-lg font-semibold text-slate-300">Data Video Tidak Tersedia</h4>
                                <p class="text-sm">Belum ada video yang diproses untuk kamera ini.</p>
                            </div>
                        {% endif %}
                    </div>
                </div>

                <div class="lg:col-span-1 space-y-6">
                    {% if stats_data %}
                    <div class="card rounded-xl p-6 flex items-center gap-5">
                        <div class="flex-shrink-0 bg-sky-500/20 p-4 rounded-full">
                            <svg class="h-8 w-8 text-sky-400" xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke-width="1.5" stroke="currentColor"><path stroke-linecap="round" stroke-linejoin="round" d="M8.25 18.75a1.5 1.5 0 01-3 0m3 0a1.5 1.5 0 00-3 0m3 0h6m-9 0H3.375a1.125 1.125 0 01-1.125-1.125V14.25m17.25 4.5a1.5 1.5 0 01-3 0m3 0a1.5 1.5 0 00-3 0m3 0h1.125c.621 0 1.125-.504 1.125-1.125V14.25m-17.25 4.5v-1.875a3.375 3.375 0 003.375-3.375h1.5a1.125 1.125 0 011.125 1.125v-1.5a3.375 3.375 0 00-3.375-3.375H3.375" /></svg>
                        </div>
                        <div>
                            <p class="text-base text-slate-400">Total Kendaraan</p>
                            <p class="text-3xl font-bold text-white">{{ total_vehicles }}</p>
                        </div>
                    </div>
                    <div class="card rounded-xl p-6 flex items-center gap-5">
                        <div class="flex-shrink-0 bg-red-500/20 p-4 rounded-full">
                           <svg class="h-8 w-8 text-red-400" xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke-width="1.5" stroke="currentColor"><path stroke-linecap="round" stroke-linejoin="round" d="M12 9v3.75m-9.303 3.376c-.866 1.5.217 3.374 1.948 3.374h14.71c1.73 0 2.813-1.874 1.948-3.374L13.949 3.378c-.866-1.5-3.032-1.5-3.898 0L2.697 16.126zM12 15.75h.007v.008H12v-.008z" /></svg>
                        </div>
                        <div>
                            <p class="text-base text-slate-400">Total Pelanggaran</p>
                            <p class="text-3xl font-bold text-white">{{ total_violations }}</p>
                        </div>
                    </div>
                    {% endif %}
                </div>
            </div>

            <div class="w-full space-y-8">
                <div class="card rounded-xl shadow-lg p-4 sm:p-6">
                    <h3 class="text-xl font-semibold mb-4">Grafik Statistik Deteksi</h3>
                    {% if stats_data %}
                        <div class="relative h-[450px]">
                            <canvas id="combinedStatsChart"></canvas>
                        </div>
                    {% else %}
                        <div class="text-center text-slate-500 p-8 py-12 border-2 border-dashed border-slate-700 rounded-lg flex flex-col items-center justify-center">
                            <svg class="h-12 w-12 text-slate-600 mb-4" xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke-width="1.5" stroke="currentColor"><path stroke-linecap="round" stroke-linejoin="round" d="M3 13.125C3 12.504 3.504 12 4.125 12h2.25c.621 0 1.125.504 1.125 1.125v6.75C7.5 20.496 6.996 21 6.375 21h-2.25A1.125 1.125 0 013 19.875v-6.75zM9.75 8.625c0-.621.504-1.125 1.125-1.125h2.25c.621 0 1.125.504 1.125 1.125v11.25c0 .621-.504 1.125-1.125 1.125h-2.25a1.125 1.125 0 01-1.125-1.125V8.625zM16.5 4.125c0-.621.504-1.125 1.125-1.125h2.25C20.496 3 21 3.504 21 4.125v15.75c0 .621-.504 1.125-1.125 1.125h-2.25a1.125 1.125 0 01-1.125-1.125V4.125z" /></svg>
                            <h4 class="text-lg font-semibold text-slate-300">Data Statistik Tidak Ditemukan</h4>
                           <p class="text-sm">Sistem sedang menunggu data statistik terbaru.</p>
                        </div>
                    {% endif %}
                </div>

                <div class="card rounded-xl shadow-lg p-4 sm:p-6">
                    <h3 class="text-xl font-semibold mb-4">Riwayat Gambar Deteksi</h3>
                    {% if images_data %}
                        <div class="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-5 xl:grid-cols-6 gap-4">
                            {% for image in images_data %}
                            <div class="gallery-item group relative cursor-pointer overflow-hidden rounded-lg shadow-md aspect-w-1 aspect-h-1"
                                 data-src="{{ image.imageURL }}"
                                 data-details="{{ image.details_string }}"
                                 data-timestamp="{{ image.datetime.strftime('%d %b %Y, %H:%M:%S') }}">
                                <img src="{{ image.imageURL }}" alt="Deteksi Lalu Lintas" class="w-full h-full object-cover group-hover:scale-105 transition-transform duration-300">
                                <div class="absolute inset-0 bg-gradient-to-t from-black/80 to-transparent"></div>
                                <div class="absolute bottom-0 left-0 p-2 text-white w-full">
                                    <p class="text-xs font-bold truncate">{{ image.details_string }}</p>
                                    <p class="text-[10px] text-slate-300">{{ image.datetime.strftime('%d %b %Y, %H:%M') }}</p>
                                </div>
                            </div>
                            {% endfor %}
                        </div>
                        
                        {% if pagination and pagination.total_pages > 1 %}
                        <nav class="flex items-center justify-between border-t border-slate-700 mt-8 pt-6">
                            <div class="flex w-0 flex-1">
                                {% if pagination.has_prev %}
                                <a href="/camera/{{ selected_camera.id }}?page={{ pagination.page - 1 }}" class="inline-flex items-center rounded-md border border-slate-600 bg-slate-800 px-4 py-2 text-sm font-medium text-slate-300 hover:bg-slate-700 transition-colors">
                                    <svg class="mr-3 h-5 w-5 text-slate-400" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 20 20" fill="currentColor" aria-hidden="true"><path fill-rule="evenodd" d="M12.79 5.23a.75.75 0 01-.02 1.06L8.832 10l3.938 3.71a.75.75 0 11-1.04 1.08l-4.5-4.25a.75.75 0 010-1.08l4.5-4.25a.75.75 0 011.06.02z" clip-rule="evenodd" /></svg>
                                    Sebelumnya
                                </a>
                                {% endif %}
                            </div>
                            <div class="hidden md:flex">
                                <span class="text-sm text-slate-400">
                                    Halaman <span class="font-medium text-slate-200">{{ pagination.page }}</span> dari <span class="font-medium text-slate-200">{{ pagination.total_pages }}</span>
                                </span>
                            </div>
                            <div class="flex w-0 flex-1 justify-end">
                                {% if pagination.has_next %}
                                <a href="/camera/{{ selected_camera.id }}?page={{ pagination.page + 1 }}" class="inline-flex items-center rounded-md border border-slate-600 bg-slate-800 px-4 py-2 text-sm font-medium text-slate-300 hover:bg-slate-700 transition-colors">
                                    Berikutnya
                                    <svg class="ml-3 h-5 w-5 text-slate-400" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 20 20" fill="currentColor" aria-hidden="true"><path fill-rule="evenodd" d="M7.21 14.77a.75.75 0 01.02-1.06L11.168 10 7.23 6.29a.75.75 0 111.04-1.08l4.5 4.25a.75.75 0 010-1.08l-4.5 4.25a.75.75 0 01-1.06-.02z" clip-rule="evenodd" /></svg>
                                </a>
                                {% endif %}
                            </div>
                        </nav>
                        {% endif %}

                    {% else %}
                        <div class="text-center text-slate-500 p-8 py-12 border-2 border-dashed border-slate-700 rounded-lg flex flex-col items-center justify-center">
                            <svg class="h-12 w-12 text-slate-600 mb-4" xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke-width="1.5" stroke="currentColor"><path stroke-linecap="round" stroke-linejoin="round" d="M2.25 15.75l5.159-5.159a2.25 2.25 0 013.182 0l5.159 5.159m-1.5-1.5l1.409-1.409a2.25 2.25 0 013.182 0l2.909 2.909m-18 3.75h16.5a1.5 1.5 0 001.5-1.5V6a1.5 1.5 0 00-1.5-1.5H3.75A1.5 1.5 0 002.25 6v12a1.5 1.5 0 001.5 1.5zm10.5-11.25h.008v.008h-.008V8.25zm.375 0a.375.375 0 11-.75 0 .375.375 0 01.75 0z" /></svg>
                            <h4 class="text-lg font-semibold text-slate-300">Tidak Ada Riwayat Gambar</h4>
                            <p class="text-sm">Belum ada gambar deteksi yang tersimpan untuk kamera ini.</p>
                        </div>
                    {% endif %}
                </div>
            </div>
            
            <script>
            {% if stats_data %}
                const stats = {{ stats_data.stats | tojson }};
                const theme = {
                    textColor: 'rgb(241, 245, 249)',
                    secondaryTextColor: 'rgb(148, 163, 184)',
                    gridColor: 'rgba(51, 65, 85, 0.5)',
                    colors: { sky: '#38BDF8', pink: '#EC4899', orange: '#F97316', emerald: '#10B981', violet: '#8B5CF6', amber: '#F59E0B', red: '#EF4444' }
                };
                Chart.defaults.color = theme.textColor;
                const combinedCtx = document.getElementById('combinedStatsChart').getContext('2d');
                const labels = ['Mobil', 'Motor', 'Truk', 'Bis', 'Sepeda', 'Angkot', 'Tidak Pakai Helm'];
                const dataPoints = [
                    stats['Mobil'] || 0,
                    stats['Motor'] || 0,
                    stats['Truk'] || 0,
                    stats['Bis'] || 0,
                    stats['Sepeda'] || 0,
                    stats['Angkot'] || 0,
                    stats['tidak_pakai_helm'] || 0
                ];
                const backgroundColors = [
                    theme.colors.sky, theme.colors.pink, theme.colors.orange, theme.colors.emerald,
                    theme.colors.violet, theme.colors.amber, theme.colors.red,
                ];
                new Chart(combinedCtx, {
                    type: 'bar',
                    data: {
                        labels: labels,
                        datasets: [{
                            label: 'Jumlah Terdeteksi', data: dataPoints, backgroundColor: backgroundColors,
                            borderColor: backgroundColors, borderWidth: 1, borderRadius: 5
                        }]
                    },
                    options: {
                        responsive: true, maintainAspectRatio: false,
                        scales: {
                            y: { beginAtZero: true, ticks: { color: theme.secondaryTextColor, precision: 0 }, grid: { color: theme.gridColor } },
                            x: { ticks: { color: theme.secondaryTextColor }, grid: { color: 'transparent' } }
                        },
                        plugins: {
                            legend: { display: false },
                            title: {
                                display: true, text: 'Statistik Deteksi Kendaraan & Pelanggaran', color: theme.textColor,
                                font: { size: 16, weight: '600' }, padding: { bottom: 20 }
                            }
                        }
                    }
                });
            {% endif %}

            document.addEventListener('DOMContentLoaded', () => {
                const modal = document.getElementById('imageModal');
                if (!modal) return;
                const modalContent = document.getElementById('modalContent');
                const modalImage = document.getElementById('modalImage');
                const modalDetails = document.getElementById('modalDetails');
                const closeModal = document.getElementById('closeModal');
                const galleryItems = document.querySelectorAll('.gallery-item');
                const showModal = (item) => {
                    modalImage.src = item.dataset.src;
                    modalDetails.innerHTML = `<p class="text-base sm:text-lg font-semibold text-slate-100">${item.dataset.details}</p><p class="text-sm text-slate-400 mt-1">${item.dataset.timestamp}</p>`;
                    modal.classList.remove('hidden'); modal.classList.add('flex');
                    document.body.style.overflow = 'hidden';
                };
                const hideModal = () => {
                    modal.classList.add('hidden');
                    document.body.style.overflow = 'auto';
                };
                galleryItems.forEach(item => { item.addEventListener('click', () => showModal(item)); });
                closeModal.addEventListener('click', hideModal);
                modal.addEventListener('click', (e) => { if (e.target === modal) hideModal(); });
                document.addEventListener('keydown', (e) => { if (e.key === 'Escape' && !modal.classList.contains('hidden')) hideModal(); });
            });
            </script>
        {% endif %}
    </main>
    
    <div id="imageModal" class="hidden fixed inset-0 bg-black/80 z-50 items-center justify-center p-4">
        <div id="modalContent" class="bg-slate-800 rounded-xl shadow-2xl max-w-3xl w-full relative p-4">
            <button id="closeModal" class="absolute top-3 right-3 text-slate-400 hover:text-white transition-colors">
                <svg xmlns="http://www.w3.org/2000/svg" class="h-8 w-8" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2"><path stroke-linecap="round" stroke-linejoin="round" d="M6 18L18 6M6 6l12 12" /></svg>
            </button>
            <img id="modalImage" src="" alt="Detail Gambar Deteksi" class="w-full h-auto max-h-[70vh] object-contain rounded-lg">
            <div id="modalDetails" class="mt-4 text-center"></div>
        </div>
    </div>

    <footer class="mt-12 py-6 text-center text-sm text-slate-500 border-t border-slate-800">
        <p>&copy; {{ current_year }} DISHUB Kota Bandung. All rights reserved.</p>
        <p class="mt-1">Dibuat oleh Pustekha-ITB & PT. LSKK. Didukung oleh A.Trisna Setiawan - AI Gemini.</p>
    </footer>
</body>
</html>
"""

# --- ROUTE FLASK ---

@app.route('/')
def index():
    """Menampilkan halaman dashboard utama dengan daftar kamera."""
    return render_template_string(HTML_TEMPLATE, cameras=CAMERAS)

@app.route('/camera/<camera_id>')
def camera_detail(camera_id):
    """Menampilkan halaman detail untuk kamera yang dipilih."""
    if camera_id not in CAMERAS:
        return "Kamera tidak ditemukan", 404

    selected_camera_info = {"id": camera_id, "name": CAMERAS[camera_id]}
    
    page = request.args.get('page', 1, type=int)
    per_page = 20
    
    latest_video = video_collection.find_one({"id_kamera": camera_id}, sort=[("datetime", -1)])
    latest_stats = stats_collection.find_one({"id_kamera": camera_id}, sort=[("datetime", -1)])
    
    # Memproses URL video untuk autoplay
    youtube_embed_url = None
    if latest_video and 'video_path' in latest_video:
        youtube_embed_url = get_youtube_embed_url(latest_video['video_path'])
    
    image_history = list(image_collection.find({"id_kamera": camera_id}, sort=[("datetime", -1)]).skip((page - 1) * per_page).limit(per_page))
    
    total_images = image_collection.count_documents({"id_kamera": camera_id})
    total_pages = (total_images + per_page - 1) // per_page
    
    pagination_info = {
        'page': page,
        'total_pages': total_pages,
        'has_next': page < total_pages,
        'has_prev': page > 1,
    }

    total_vehicles = 0
    total_violations = 0
    if latest_stats and 'stats' in latest_stats:
        stats = latest_stats['stats']
        vehicle_types = ['Mobil', 'Motor', 'Truk', 'Bis', 'Sepeda', 'Angkot']
        violation_types = ['tidak_pakai_helm']
        
        for v_type in vehicle_types:
            total_vehicles += stats.get(v_type, 0)
            
        for v_type in violation_types:
            total_violations += stats.get(v_type, 0)

    for img in image_history:
        details_list = []
        detection_data = img.get('hasil_deteksi', {})

        if isinstance(detection_data, dict):
            jenis = detection_data.get('jenis_kendaraan', 'N/A')
            warna = detection_data.get('warna', '')
            details_list.append(f"{jenis} {warna}".strip())
            plat = detection_data.get('plat_nomor')
            if plat and plat != "Tidak Terdeteksi":
                details_list.append(f"Plat: {plat}")
            pelanggaran = detection_data.get('pelanggaran', [])
            if pelanggaran:
                details_list.extend(pelanggaran)
        else:
            details_list.append(str(detection_data))
        img['details_string'] = ', '.join(details_list)

        if not img.get('imageURL'):
            img['imageURL'] = "/static/image/placeholder.png"
            print(f"Peringatan: Dokumen {img.get('_id')} tidak memiliki field 'imageURL'.")

    return render_template_string(
        HTML_TEMPLATE,
        selected_camera=selected_camera_info,
        cameras=CAMERAS,
        youtube_embed_url=youtube_embed_url, # Mengirim URL yang sudah diproses
        stats_data=latest_stats,
        images_data=image_history,
        pagination=pagination_info,
        total_vehicles=total_vehicles,
        total_violations=total_violations
    )

if __name__ == '__main__':
    if not os.path.exists('output_videos'):
        os.makedirs('output_videos')
    app.run(debug=True, host='0.0.0.0', port=5001)