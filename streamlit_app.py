import io
import os
import joblib
import streamlit as st
import pandas as pd

st.set_page_config(page_title="Prediksi Kebangkrutan Perusahaan", page_icon="📊", layout="wide")

MODEL_PATH = "models/best_bankruptcy_model.joblib"
NUMERIC_FEATURES = ["fyear", *[f"X{i}" for i in range(1, 19)], "MajorGroup"]
CATEGORICAL_FEATURES = ["Division"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

SIC_DIVISIONS = {
    "A": "Pertanian, Kehutanan, dan Perikanan", "B": "Pertambangan",
    "C": "Konstruksi", "D": "Manufaktur",
    "E": "Transportasi, Komunikasi, dan Utilitas", "F": "Perdagangan Grosir",
    "G": "Perdagangan Eceran", "H": "Keuangan, Asuransi, dan Properti",
    "I": "Jasa", "J": "Administrasi Publik",
}
SIC_GROUPS = {
    "A": range(1, 10), "B": range(10, 15), "C": range(15, 18), "D": range(20, 40),
    "E": range(40, 50), "F": range(50, 52), "G": range(52, 60), "H": range(60, 68),
    "I": range(70, 90), "J": range(91, 100),
}

# Kolom: (nama Indonesia, penjelasan)
COLUMNS = {
    "company_name": ("Nama perusahaan", "Identitas perusahaan; tidak dipakai model."),
    "fyear": ("Tahun fiskal", "Tahun laporan keuangan."),
    "X1": ("Aset lancar", "Kas, piutang, persediaan, dan aset lain yang cair dalam setahun."),
    "X2": ("Harga pokok penjualan", "Biaya langsung untuk menghasilkan barang atau jasa."),
    "X3": ("Depresiasi dan amortisasi", "Penyusutan nilai aset berwujud dan tak berwujud."),
    "X4": ("EBITDA", "Laba sebelum bunga, pajak, depresiasi, dan amortisasi."),
    "X5": ("Persediaan", "Nilai barang dan bahan yang belum terjual."),
    "X6": ("Laba bersih", "Laba setelah semua biaya; negatif berarti rugi."),
    "X7": ("Total piutang", "Uang yang belum dibayar pihak lain kepada perusahaan."),
    "X8": ("Nilai pasar", "Kapitalisasi pasar saham perusahaan."),
    "X9": ("Penjualan bersih", "Penjualan dikurangi retur dan potongan."),
    "X10": ("Total aset", "Seluruh kekayaan perusahaan."),
    "X11": ("Utang jangka panjang", "Utang yang jatuh tempo lebih dari setahun."),
    "X12": ("EBIT", "Laba sebelum bunga dan pajak."),
    "X13": ("Laba kotor", "Penjualan dikurangi harga pokok penjualan."),
    "X14": ("Liabilitas lancar", "Kewajiban yang jatuh tempo dalam setahun."),
    "X15": ("Laba ditahan", "Akumulasi laba yang tidak dibagikan sebagai dividen."),
    "X16": ("Total pendapatan", "Seluruh pendapatan perusahaan."),
    "X17": ("Total liabilitas", "Seluruh kewajiban perusahaan."),
    "X18": ("Total beban operasional", "Seluruh biaya untuk menjalankan usaha."),
    "MajorGroup": ("Kelompok utama SIC", "Dua digit pertama kode industri SIC, mis. 36."),
    "Division": ("Divisi SIC", "Huruf A–J untuk sektor industri."),
}
GROUPS = {
    "Identitas dan industri": ["company_name", "fyear", "MajorGroup", "Division"],
    "Aset": ["X1", "X5", "X7", "X10"],
    "Utang dan modal": ["X11", "X14", "X17", "X15", "X8"],
    "Pendapatan dan biaya": ["X9", "X16", "X2", "X18", "X3"],
    "Laba": ["X13", "X4", "X12", "X6"],
}
COLUMN_CONFIG = {
    k: st.column_config.Column(f"{k} · {v[0]}", help=v[1]) for k, v in COLUMNS.items()
}

st.markdown("""
<style>
[data-testid="stSidebar"] {background:#111a30;}
[data-testid="stSidebar"] :is(h2,p,span,label) {color:#e8ebf4;}
[data-testid="stSidebar"] [role="radiogroup"] {width:100%; gap:.3rem;}
[data-testid="stSidebar"] label[data-baseweb="radio"] {width:100%; margin:0; padding:.6rem .8rem; border-radius:8px;}
[data-testid="stSidebar"] label[data-baseweb="radio"] > div:first-child {display:none;}
[data-testid="stSidebar"] label[data-baseweb="radio"]:hover {background:#1f2a45;}
[data-testid="stSidebar"] label[data-baseweb="radio"]:has(input:checked) {background:#ff9800;}
[data-testid="stSidebar"] label[data-baseweb="radio"]:has(input:checked) :is(p,span) {color:#111a30; font-weight:600;}
[data-testid="stHeader"] {background:transparent;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"File model tidak ditemukan: {MODEL_PATH}")
    return joblib.load(MODEL_PATH)


def create_csv_template():
    return pd.DataFrame(columns=["company_name"] + FEATURES).to_csv(index=False).encode("utf-8")


def create_excel_template():
    buffer = io.BytesIO()
    pd.DataFrame(columns=["company_name"] + FEATURES).to_excel(buffer, index=False)
    return buffer.getvalue()


def read_data(file):
    if file.name.lower().endswith(".csv"):
        return pd.read_csv(file)
    return pd.read_excel(file)  # sheet pertama


def division_from_group(value):
    number = pd.to_numeric(value, errors="coerce")
    return next((d for d, r in SIC_GROUPS.items() if number in r), None)


def validate_data(data):
    data = data.copy()
    # Division kosong diisi otomatis dari MajorGroup
    if "MajorGroup" in data.columns:
        auto = data["MajorGroup"].map(division_from_group)
        data["Division"] = data["Division"].fillna(auto) if "Division" in data.columns else auto

    missing = [c for c in FEATURES if c not in data.columns]
    if missing:
        raise ValueError("Kolom berikut belum tersedia: " + ", ".join(missing))
    if data.empty:
        raise ValueError("File CSV tidak memiliki data.")

    input_data = data[FEATURES].copy()
    for col in NUMERIC_FEATURES:
        input_data[col] = pd.to_numeric(input_data[col], errors="coerce")
    input_data["Division"] = input_data["Division"].astype("object")

    empty = input_data.isnull().sum()
    empty = empty[empty > 0]
    if not empty.empty:
        details = ", ".join(f"{c} ({COLUMNS[c][0]}): {n}" for c, n in empty.items())
        raise ValueError(f"Ada nilai kosong atau tidak valid pada {details}.")
    return input_data


def predict_data(data, threshold):
    classes = list(model.classes_)
    if 1 not in classes:
        raise ValueError("Kelas Failed dengan label 1 tidak ditemukan.")
    proba = model.predict_proba(data)[:, classes.index(1)]
    return pd.DataFrame({
        "Prediksi": ["Failed" if p >= threshold else "Alive" for p in proba],
        "Probabilitas Failed (%)": (proba * 100).round(2),
    })


try:
    model = load_model()
except Exception as e:
    st.error(f"Gagal memuat model: {e}")
    st.info("Pastikan versi scikit-learn sama dengan saat model disimpan.")
    st.stop()

ICONS = {"Dashboard": ":material/dashboard:", "Arti Kolom CSV": ":material/table_chart:",
         "Tentang Aplikasi": ":material/info:"}
st.sidebar.header("📊 Menu Aplikasi")
menu = st.sidebar.radio("Menu", list(ICONS), format_func=lambda m: f"{ICONS[m]} {m}",
                        label_visibility="collapsed")
st.sidebar.divider()
threshold = st.sidebar.slider("Threshold prediksi", 0.05, 0.95, 0.50, 0.05)
st.sidebar.caption("Perusahaan diberi status Failed jika probabilitasnya minimal sebesar angka ini.")

st.title("📊 Sistem Prediksi Kebangkrutan Perusahaan")
st.write("Aplikasi ini menggunakan algoritma **Decision Tree Classifier** untuk mengidentifikasi "
         "perusahaan yang memiliki karakteristik serupa dengan perusahaan berstatus Failed pada data pelatihan.")
st.warning("Hasil prediksi merupakan indikasi berdasarkan pola pada dataset, "
           "bukan kepastian bahwa perusahaan akan bangkrut di masa depan.")

if menu == "Dashboard":
    st.header("Prediksi Status Perusahaan")
    st.write("Unggah file CSV atau Excel yang berisi data perusahaan. Anda dapat mengunggah "
             "satu perusahaan maupun banyak perusahaan sekaligus.")
    st.download_button("📥 Download template CSV", create_csv_template(),
                       "template_data_perusahaan.csv", "text/csv")
    st.download_button("📥 Download template Excel", create_excel_template(),
                       "template_data_perusahaan.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    uploaded = st.file_uploader("Unggah file CSV atau Excel (satu atau banyak baris)",
                                type=["csv", "xlsx", "xls"])

    if uploaded is not None:
        try:
            raw = read_data(uploaded)
            st.subheader("Pratinjau data")
            st.caption(f"{len(raw)} baris. Arahkan kursor ke judul kolom untuk melihat artinya.")
            st.dataframe(raw.head(10), column_config=COLUMN_CONFIG, use_container_width=True)

            run_key = (uploaded.name, uploaded.size, threshold)
            if st.button("🔍 Jalankan prediksi", type="primary", use_container_width=True):
                st.session_state.run_key = run_key

            # Hasil tetap tampil setelah tombol download ditekan
            if st.session_state.get("run_key") == run_key:
                result = pd.concat(
                    [raw.reset_index(drop=True), predict_data(validate_data(raw), threshold)], axis=1)
                failed = int((result["Prediksi"] == "Failed").sum())
                alive = len(result) - failed

                st.subheader("Ringkasan hasil")
                c1, c2, c3 = st.columns(3)
                c1.metric("Total data", len(result))
                c2.metric("Prediksi Failed", failed)
                c3.metric("Prediksi Alive", alive)

                front = [c for c in ["company_name", "fyear", "Prediksi", "Probabilitas Failed (%)"]
                         if c in result.columns]
                with st.container(border=True):
                    left, right = st.columns([3, 1])
                    query = left.text_input("Cari perusahaan", placeholder="Ketik nama perusahaan")
                    status = right.selectbox("Status", ["Semua", "Alive", "Failed"])
                    view = result[front + [c for c in result.columns if c not in front]]
                    if query and "company_name" in view.columns:
                        view = view[view["company_name"].astype(str).str.contains(query, case=False, regex=False)]
                    if status != "Semua":
                        view = view[view["Prediksi"] == status]
                    st.dataframe(view, column_config=COLUMN_CONFIG,
                                 use_container_width=True, hide_index=True)
                st.bar_chart(pd.DataFrame({"Jumlah": [alive, failed]}, index=["Alive", "Failed"]))
                st.download_button("📥 Download hasil prediksi",
                                   result.to_csv(index=False).encode("utf-8"),
                                   "hasil_prediksi_kebangkrutan.csv", "text/csv",
                                   use_container_width=True)
        except Exception as e:
            st.error(f"Data tidak bisa diproses: {e}")

elif menu == "Arti Kolom CSV":
    st.subheader("Arti setiap header pada template")
    st.caption("Nilai keuangan mengikuti satuan data latih (pada dataset aslinya umumnya juta USD).")
    for title, keys in GROUPS.items():
        st.markdown(f"**{title}**")
        st.table(pd.DataFrame(
            [(COLUMNS[k][0], COLUMNS[k][1]) for k in keys],
            index=keys, columns=["Nama", "Penjelasan"]))

    st.subheader("Klasifikasi industri SIC")
    st.table(pd.DataFrame(
        [(name, f"{SIC_GROUPS[d].start:02d}–{SIC_GROUPS[d].stop - 1:02d}")
         for d, name in SIC_DIVISIONS.items()],
        index=list(SIC_DIVISIONS), columns=["Sektor (Division)", "MajorGroup"]))
    st.info("Jika Division dikosongkan, aplikasi mengisinya dari MajorGroup.")

else:
    st.markdown("""
Implementasi data mining untuk klasifikasi status kebangkrutan perusahaan.

- Algoritma: Decision Tree Classifier
- Evaluasi: 5-Fold Cross Validation, model dipilih berdasarkan F1-score
- Kelas 0: Alive, kelas 1: Failed
- Format model: Joblib

Aplikasi ini alat bantu, bukan pengganti analisis keuangan profesional.
""")