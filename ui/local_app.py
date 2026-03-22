import os
import streamlit as st
import requests
import py3Dmol
from stmol import showmol

API_URL = "http://127.0.0.1:8000/predict"

st.set_page_config(page_title="EquiLigandFM", layout="wide")
st.title("EquiLigandFM: Generative SBDD")
st.markdown("**Метод:** Equivariant Flow Matching | **Статс:** В разработке")

with st.sidebar:
    st.header("1. Мишень (Белок)")
    uploaded_file = st.file_uploader("Загрузите файл белка/кармана в формате PDB", type=["pdb"])

    st.header("2. Координаты кармана")
    use_center = st.checkbox("Задать координаты вручную", value=False)

    center_x = st.number_input("Targer X", value=0.0, step=0.1) if use_center else 0.0
    center_y = st.number_input("Targer Y", value=0.0, step=0.1) if use_center else 0.0
    center_z = st.number_input("Targer Z", value=0.0, step=0.1) if use_center else 0.0

    st.header("3. Размер лиганда")
    auto_lig_size = st.checkbox("Определить размер автоматически", value=True)

    if auto_lig_size:
        num_atoms = None
        st.info("Количество атомов лиганда будет выбрано случайно из эмпирического распределения CrossDocked (обычно 15-35).")
    else:
        num_atoms = st.slider("Точное количество тяжелых атомов", min_value=5, max_value=60, value=25)

    st.markdown("---")
    generate_btn = st.button("Сгенерировать лиганд", type="primary", use_container_width=True)

col1, col2 = st.columns(2)

if uploaded_file:
    pdb_content = uploaded_file.getvalue().decode("utf-8")

    with col1:
        st.subheader("Белок-мишень (Сайт связывания)")
        view = py3Dmol.view(width=500, height=500)
        view.addModel(pdb_content, "pdb")
        view.setStyle({"cartoon": {"color": "spectrum"}, "stick": {"radius": "0.15"}})

        if use_center:
            view.addSphere({"center": {"x": center_x, "y": center_y, "z": center_z}, "radius": 4.0, "color": "red", "aplha": 0.5})

        view.zoomTo()
        showmol(view, height=500, width=500)

    if generate_btn:
        with st.spinner("Запуск Flow Matching ODE Solver..."):
            files = {"file": (uploaded_file.name, uploaded_file.getvalue())}
            data = {}
            if use_center:
                data.update({"center_x": center_x, "center_y": center_y, "center_z": center_z})
            
            if not auto_lig_size and num_atoms is not None:
                data.update({"num_ligand_atoms": num_atoms})

            try:
                response = requests.post(API_URL, files=files, data=data)
                if response.status_code == 200:
                    response_data = response.json()
                    sdf_result = response_data["sdf_content"]

                    with col2:
                        st.subheader("Сгенерированный лиганд")
                        view_result = py3Dmol.view(width=500, height=500)
                        view_result.addModel(pdb_content, "pdb")
                        view_result.setStyle({"cartoon": {"color": "white", "opacity": 0.5}})
                        view_result.addModel(sdf_result, "sdf")
                        view_result.setStyle({"model": -1}, {"stick": {"colorscheme": "greenCarbon", "radius": 0.15}, "sphere": {"colorsheme": "greenCarbon", "radius": 0.4}})
                        view_result.zoomTo()
                        showmol(view_result, height=500, width=500)
                    
                    st.success(f"Лиганд успешно сгенерирован! Количество атомов: {response_data['num_atoms']}")
                    st.download_button("Скачать SDF файл лиганда", data=sdf_result, file_name="generated_ligand.sdf")
                else:
                    st.error(f"Ошибка сервера: {response.status_code} - {response.text}")
            except Exception as e:
                st.error(f"Ошибка подключения: {str(e)}")
else:
    st.info("Пожалуйста, загрузите файл белка в формате PDB для начала генерации лиганда.")

