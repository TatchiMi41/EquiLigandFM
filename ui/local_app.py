import streamlit as st
import requests
import py3Dmol
from stmol import showmol
import pandas as pd
import io

API_URL = "http://127.0.0.1:8000/predict"

st.set_page_config(page_title="EquiLigandFM", layout="wide", page_icon="🧬")
st.title("EquiLigandFM: Generative SBDD")
st.markdown("**Метод:** Equivariant Flow Matching | **Пайплайн:** Generate-and-Filter")

# Инициализация состояния (Session State)
# Решает проблему Streamlit: переменные не будут сброшены при взаимодействии с селектом или чекбоксами
if "results" not in st.session_state:
    st.session_state.results = []
if "pdb_content" not in st.session_state:
    st.session_state.pdb_content = ""
if "center_x" not in st.session_state:
    st.session_state.center_x = 0.0
if "center_y" not in st.session_state:
    st.session_state.center_y = 0.0
if "center_z" not in st.session_state:
    st.session_state.center_z = 0.0
if "use_center" not in st.session_state:
    st.session_state.use_center = False

with st.sidebar:
    st.header("1. Мишень (Белок)")
    uploaded_file = st.file_uploader("Загрузите файл белка/кармана в формате PDB", type=["pdb"])

    st.header("2. Координаты кармана")
    use_center = st.checkbox("Задать координаты вручную", value=False)
    center_x = st.number_input("Target X", value=0.0, step=0.1, disabled=not use_center)
    center_y = st.number_input("Target Y", value=0.0, step=0.1, disabled=not use_center)
    center_z = st.number_input("Target Z", value=0.0, step=0.1, disabled=not use_center)

    st.header("3. Размер лиганда и размер батча")
    auto_lig_size = st.checkbox("Определить размер автоматически", value=True)
    if auto_lig_size:
        num_atoms = None
        st.info("Количество атомов лиганда будет выбрано случайно из эмпирического распределения (обычно 15-35).")
    else:
        num_atoms = st.slider("Точное количество тяжелых атомов", min_value=5, max_value=60, value=25)

    batch_size = st.slider("Количество молекул для генерации (Батч)", min_value=1, max_value=20, value=1)

st.markdown("### Настройка пайплайна генерации")

col_params1, col_params2, col_params3 = st.columns(3)

with col_params1:
    with st.expander("⚙️ Генерация (ODE & FM)"):
        ode_steps = st.slider("Шаги интегратора (ODE)", min_value=10, max_value=150, value=50, step=10)
        guidance_scale = st.slider("Guidance Scale (Стерика)", min_value=0.0, max_value=5.0, value=1.0, step=0.1)
        temperature = st.slider("Шум сэмплинга (Температура)", min_value=0.1, max_value=2.0, value=1.0, step=0.1)

with col_params2:
    with st.expander("🧪 Пост-процессинг"):
        use_uff = st.checkbox("UFF релаксация (RDkit)", value=True, help="Исправляет геометрию лиганда после генерации.")
        soft_valence = st.checkbox("Мягкие потенциалы (Soft Valence)", value=False, help="Позволяет собирать молекулы даже при небольших ошибках валентности")

with col_params3:
    with st.expander("Фильтрация"):
        reject_sampling = st.checkbox("Отбраковывать неудачные генерации", value=False, help="Если включено, молекулы с ошибками валидации будут отбраковываться и не отображаться.")
        max_attempts = st.number_input("Макс. попыток генерации", min_value=1, max_value=100000000, value=10, disabled=not reject_sampling, help="Макс. количество попыток генерации для каждой молекулы в случае отбраковки.")

        st.markdown("**Пороги фильтрации:**")
        use_posebusters = st.checkbox("PoseBusters (Проверка геометрии)", value=False)
        vina_threshold = st.slider("Max Vina Score (kcal/mol)", min_value=-15.0, max_value=0.0, value=-7.0, step=0.05, help="Чем отрицательнее, тем лучше. Отбрасываются молекулы с энергией ВЫШЕ (хуже) этого значения.")
        qed_threshold = st.slider("Min QED Score (Drug-likeness)", min_value=0.0, max_value=1.0, value=0.4, step=0.05)
        sa_threshold = st.slider("Max Synthetic Accessibility (SA)", min_value=1.0, max_value=10.0, value=4.0, step=0.5)
        lipinski_max = st.selectbox("Макс. кол-во нарушений правила Липински", options=[0, 1, 2, 3, 4], index=1)

st.markdown("---")

generate_btn = st.button("Сгенерировать лиганд", type="primary", use_container_width=True)

if uploaded_file and generate_btn:
    pdb_content = uploaded_file.getvalue().decode("utf-8")
    
    with st.spinner("Запуск пайплайна... Это может занять время, если включен докинг."):
        files = {"file": (uploaded_file.name, uploaded_file.getvalue())}
        data = {
            "batch_size": batch_size,
            "ode_steps": ode_steps,
            "guidance_scale": guidance_scale,
            "temperature": temperature,
            "use_uff": use_uff,
            "soft_valence": soft_valence,
            "reject_sampling": reject_sampling,
            "max_attempts": max_attempts,
            "use_posebusters": use_posebusters,
            "vina_threshold": vina_threshold,
            "qed_threshold": qed_threshold,
            "sa_threshold": sa_threshold,
            "lipinski_max": lipinski_max
        }
        if use_center:
            data.update({"center_x": center_x, "center_y": center_y, "center_z": center_z})
        if not auto_lig_size and num_atoms is not None:
            data.update({"num_ligand_atoms": num_atoms})

        try:
            response = requests.post(API_URL, files=files, data=data)

            if response.status_code == 200:
                response_data = response.json()
                
                # Кэшируем результаты в состояние, чтобы они выживали между ререндерами
                st.session_state.results = response_data.get("results", [])
                st.session_state.pdb_content = pdb_content
                st.session_state.center_x = center_x
                st.session_state.center_y = center_y
                st.session_state.center_z = center_z
                st.session_state.use_center = use_center
                
                if not st.session_state.results:
                    st.warning("Не удалось сгенерировать молекулы, проходящие фильтры. Попробуйте увеличить количество попыток или ослабить пороги фильтрации.")
                else:
                    st.success(f"Успешно сгенерировано молекул: {len(st.session_state.results)}")
            else:
                st.error(f"Ошибка сервера: {response.status_code} - {response.text}")
        except Exception as e:
            st.error(f"Ошибка подключения к API: {str(e)}")

# Отрисовка молекул из надежного закешированного session_state
if st.session_state.results and st.session_state.pdb_content:
    results = st.session_state.results
    pdb_content = st.session_state.pdb_content

    tab_viz, tab_metrics = st.tabs(["3D Визуализация", "Метрики"])

    with tab_viz:
        mol_idx = 0
        if len(results) > 1:
            mol_options = [f"Лиганд №{i+1} (Vina: {r.get('metrics', {}).get('Vina', 'N/A')})" for i, r in enumerate(results)]
            selected_mol_label = st.selectbox("Выберите молекулу для визуализации", options=mol_options)
            mol_idx = mol_options.index(selected_mol_label)
        
        sdf_result = results[mol_idx].get("sdf_content", "")

        view = py3Dmol.view(width=800, height=500)
        view.addModel(pdb_content, "pdb")
        view.setStyle({"cartoon": {"color": "white", "opacity": 0.5}})
        
        if sdf_result:
            view.addModel(sdf_result, "sdf")
            view.setStyle({"model": -1}, {"stick": {"colorscheme": "greenCarbon", "radius": 0.15}, "sphere": {"colorscheme": "greenCarbon", "radius": 0.4}})
        
        if st.session_state.use_center:
            view.addSphere({"center": {"x": st.session_state.center_x, "y": st.session_state.center_y, "z": st.session_state.center_z}, "radius": 4.0, "color": "red", "opacity": 0.3})
        
        view.zoomTo()
        showmol(view, height=500, width=800)

        if sdf_result:
            st.download_button(
                label="Скачать текущий SDF",
                data=sdf_result,
                file_name=f"ligand_{mol_idx+1}.sdf",
                key="btn_download_single"
            )
    
    with tab_metrics:
        df_data = []
        all_sdfs = ""
        for i, r in enumerate(results):
            row = {"ID": f"Ligand_{i+1}", "Atoms": r.get("num_atoms", 0)}
            row.update(r.get("metrics", {}))
            df_data.append(row)
            all_sdfs += r.get("sdf_content", "") + "\n$$$$\n"
        
        df = pd.DataFrame(df_data)
        st.dataframe(df, use_container_width=True)

        csv_buffer = io.BytesIO()
        df.to_csv(csv_buffer, index=False)

        col_dl1, col_dl2 = st.columns(2)
        with col_dl1:
            st.download_button("Скачать метрики (CSV)", data=csv_buffer.getvalue(), file_name="metrics.csv", mime="text/csv")
        with col_dl2:
            st.download_button("Скачать все лиганды (SDF)", data=all_sdfs, file_name="all_ligands.sdf")
elif not uploaded_file:
    st.info("Пожалуйста, загрузите PDB файл мишени в боковой панели, чтобы начать работу.")