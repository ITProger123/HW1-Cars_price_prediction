from feature_engineering import CarFeatureEngineer
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import phik
from phik import resources, report
import re

# Загрузка данных и модели для отрисовки
@st.cache_data
def load_data():
    df_train = pd.read_csv("data/train_prepare.csv")
    df_test  = pd.read_csv("data/test_prepare.csv")
    return df_train, df_test

@st.cache_resource
def load_model():
    return joblib.load("car_price_pipeline.pkl")

df_train, df_test = load_data()


# Словарь для осмысленных названий признаков
FEATURE_NAMES = {
    'year': 'Год выпуска',
    'km_driven': 'Пробег (км)',
    'mileage': 'Расход топлива (км/л)',
    'engine': 'Объём двигателя (см³)',
    'max_power': 'Мощность (л.с.)',
    'torque': 'Крутящий момент (Н·м)',
    'max_torque_rpm': 'Обороты макс. момента (об/мин)',
    'seats': 'Количество мест',
    'fuel': 'Тип топлива',
    'seller_type': 'Тип продавца',
    'transmission': 'Коробка передач',
    'owner': 'Владелец',
    'brand': 'Бренд',
    'age': 'Возраст авто (лет)',
    'power_per_liter': 'Удельная мощность (л.с./л)'
}



# ---------------------------------------------------------
# 2. Боковая панель с навигацией
# ---------------------------------------------------------
st.sidebar.title("🚗 Car Price Predictor")
page = st.sidebar.radio(
    "Раздел",
    ["📊 EDA", "🔍 Сравнение train/test", "🎯 Предсказание", "🧮 Веса модели"],
)

# ---------------------------------------------------------
# 3. РАЗДЕЛ «EDA» — только train (исторические данные)
# ---------------------------------------------------------
if page == "📊 EDA":
    st.header("📊 Разведочный анализ данных")
    st.info("На графиках также показаны распределения некоторых признаков после feature engineering")
    
    # --------------------------------------------------------
    # 1. Распределение таргета (с цифрами в легенде)
    # ---------------------------------------------------------
    st.subheader("Распределение цены автомобиля")
    
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.histplot(df_train["selling_price"], bins=60, ax=ax, color="steelblue", alpha=0.7)
    
    mean_val = df_train["selling_price"].mean()
    median_val = df_train["selling_price"].median()
    
    ax.axvline(mean_val, color="red", ls="--", lw=2, 
               label=f"Среднее: {mean_val/1000:,.0f} тыс. руб.")
    ax.axvline(median_val, color="green", ls="--", lw=2, 
               label=f"Медиана: {median_val/1000:,.0f} тыс. руб.")
    
    ax.set_xlabel("Цена (руб.)")
    ax.set_ylabel("Количество авто")
    ax.legend(loc='upper right')
    st.pyplot(fig)
    st.info(f"Распределение ассиметричное с тяжелым правым хвостом. Среднее ({mean_val/1000:,.0f} тыс.) "
            f"выше медианы ({median_val/1000:,.0f} тыс.), так как на рынке есть дорогие автомобили")

    # ---------------------------------------------------------
    # 2. Матрица корреляции Phi_K
    # ---------------------------------------------------------
    st.subheader("Матрица корреляции Phi_K")
    st.markdown("""
        *Phi_K — это метрика, которая улавливает нелинейные зависимости и корректно работает 
        со смешанными типами данных (числа + категории). Значения от 0 до 1, где 
        1 — сильная зависимость, 0 — связи нет.*
    """)
    
    # Для Phi_K нужно выделить интервальные признаки
    interval_cols = ['selling_price', 'year', 'km_driven', 'mileage', 'engine', 
                     'max_power', 'torque', 'max_torque_rpm']
    
    # Ограничим колонки для скорости (без name, так как там 2000 категорий)
    phik_cols = ['selling_price', 'year', 'km_driven', 'mileage', 'engine',
                 'max_power', 'torque', 'max_torque_rpm', 'seats',
                 'fuel', 'seller_type', 'transmission', 'owner']
    
    with st.spinner("Расчет матрицы Phi_K... (может занять 10-15 секунд)"):
        phik_corr = df_train[phik_cols].phik_matrix(interval_cols=interval_cols)
    
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(phik_corr, annot=True, fmt='.2f', cmap='viridis', 
                vmin=0, vmax=1, square=True, ax=ax, cbar_kws={'shrink': 0.8})
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    st.pyplot(fig)

    # ---------------------------------------------------------
    # 3. Распределение числовых признаков (селектор + box + hist)
    # ---------------------------------------------------------
    st.subheader("Распределение числовых признаков")
    
    num_features = ['year', 'km_driven', 'mileage', 'engine', 'max_power', 'torque', 'max_torque_rpm', 'seats']
    
    # Селектор с осмысленными названиями
    selected_num = st.selectbox(
        "Выберите числовой признак для анализа:",
        options=num_features,
        format_func=lambda x: f"{FEATURE_NAMES.get(x, x)} ({x})"
    )
    
    col1, col2 = st.columns([5, 7])
    
    with col1:
        # Горизонтальный боксплот (перевернутый)
        fig_box, ax_box = plt.subplots(figsize=(5, 5))
        sns.boxplot(y=df_train[selected_num], ax=ax_box, color="coral", width=0.4)
        ax_box.set_ylabel(FEATURE_NAMES.get(selected_num, selected_num), fontsize=12)
        ax_box.set_title("Boxplot (выбросы)")
        plt.tight_layout() 
        st.pyplot(fig_box)
        
    with col2:
        # Гистограмма
        fig_hist, ax_hist = plt.subplots(figsize=(7, 5))
        sns.histplot(df_train[selected_num], bins=40, kde=True, ax=ax_hist, color="steelblue")
        ax_hist.set_xlabel(FEATURE_NAMES.get(selected_num, selected_num), fontsize=12)
        ax_hist.set_ylabel("Количество авто")
        ax_hist.set_title("Распределение (Histogram)")
        plt.tight_layout() 
        st.pyplot(fig_hist)

    # ---------------------------------------------------------
    # 4. Средняя цена по категориям (bar + box)
    # ---------------------------------------------------------
    st.subheader("Анализ категориальных признаков")
    
    cat_features = ['fuel', 'seller_type', 'transmission', 'owner', 'brand']
    
    selected_cat = st.selectbox(
        "Выберите категориальный признак:",
        options=cat_features,
        format_func=lambda x: FEATURE_NAMES.get(x, x)
    )
    
    # 4.1 Bar chart медианной цены
    st.markdown(f"**Медианная цена в разрезе: {FEATURE_NAMES.get(selected_cat, selected_cat)}**")
    fig_bar, ax_bar = plt.subplots(figsize=(10, 4))
    median_by_cat = df_train.groupby(selected_cat)["selling_price"].median().sort_values()
    median_by_cat.plot(kind="barh", ax=ax_bar, color="seagreen")
    ax_bar.set_xlabel("Медианная цена, руб.")
    ax_bar.set_ylabel(FEATURE_NAMES.get(selected_cat, selected_cat))
    st.pyplot(fig_bar)
    
    # 4.2 Boxplot (категория по X, цена по Y)
    st.markdown(f"**Распределение цены в разрезе: {FEATURE_NAMES.get(selected_cat, selected_cat)}**")
    fig_cat_box, ax_cat_box = plt.subplots(figsize=(10, 5))
    
    # Сортируем категории по медиане для красоты
    order = df_train.groupby(selected_cat)["selling_price"].median().sort_values().index
    
    sns.boxplot(data=df_train, x=selected_cat, y="selling_price", 
                order=order, ax=ax_cat_box, color="lightblue")
    ax_cat_box.set_xlabel(FEATURE_NAMES.get(selected_cat, selected_cat))
    ax_cat_box.set_ylabel("Цена (руб.)")
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    st.pyplot(fig_cat_box)
    
    st.caption("Ящик с усами показывает медиану, межквартильный размах (IQR) и выбросы. "
               "Чем выше медиана — тем дороже сегмент.")

    # ---------------------------------------------------------
    # 5. Связь признака с ценой (scatter)
    # ---------------------------------------------------------
    st.subheader("Связь признака с ценой")
    
    # Уберем 'seats' из скеттеров, так как это скорее категория
    scatter_features = ['year', 'km_driven', 'mileage', 'engine', 'max_power', 'torque', 'max_torque_rpm']
    
    selected_scatter = st.selectbox(
        "Выберите признак для оси X:",
        options=scatter_features,
        format_func=lambda x: FEATURE_NAMES.get(x, x)
    )
    
    fig_scatter, ax_scatter = plt.subplots(figsize=(10, 5))
    sns.scatterplot(data=df_train, x=selected_scatter, y="selling_price", 
                    alpha=0.3, s=15, ax=ax_scatter, color="purple")
    
    # Добавим линию тренда для наглядности
    sns.regplot(data=df_train, x=selected_scatter, y="selling_price", 
                scatter=False, ax=ax_scatter, color="red", line_kws={"lw": 2, "ls": "--"}, label='Тренд')
    plt.legend()
    ax_scatter.set_xlabel(FEATURE_NAMES.get(selected_scatter, selected_scatter))
    ax_scatter.set_ylabel("Цена (руб.)")
    st.pyplot(fig_scatter)
    st.caption("Тренд показывает, как меняется целевая переменная в зависимости от значения признака")

# ---------------------------------------------------------
# 4. РАЗДЕЛ «Сравнение train/test» — здесь test уместен
# ---------------------------------------------------------
elif page == "🔍 Сравнение train/test":
    st.header("🔍 Сравнение train и test")
    st.markdown(
        "Цель — убедиться, что распределения согласованы: "
        "модель, обученная на train, будет корректно работать на данных той же природы."
    )

    # 4.1 Overlay KDE
    st.subheader("Распределение цены: train vs test")
    fig, ax = plt.subplots(figsize=(10, 4))
    sns.kdeplot(df_train["selling_price"], label="train", fill=True, ax=ax)
    sns.kdeplot(df_test["selling_price"], label="test",  fill=True, ax=ax)
    ax.legend()
    st.pyplot(fig)


    # 4.2 Сравнение числовых
    st.subheader("Сравнение числовых признаков: train vs test")
    num_features = ['year', 'km_driven', 'mileage', 'engine', 'max_power', 'torque', 'max_torque_rpm', 'seats']
    selected_num_col = st.selectbox("Признак", options=num_features, format_func=lambda x: FEATURE_NAMES.get(x, x))
    fig, ax = plt.subplots(figsize=(10, 4))
    sns.kdeplot(df_train[selected_num_col], label="train", fill=True, ax=ax)
    sns.kdeplot(df_test[selected_num_col], label="test", fill=True, ax=ax)
    ax.legend()
    st.pyplot(fig)

# ---------------------------------------------------------
# 5. РАЗДЕЛ «Предсказание» — test не нужен, работаем со своими данными
# ---------------------------------------------------------

elif page == "🎯 Предсказание":
    st.header("🎯 Предсказание стоимости автомобиля")
    st.markdown("Введите характеристики автомобиля вручную или загрузите CSV-файл с данными.")
    # Загружаем пайплайн
    model = load_model()
    
    # Создаем две вкладки
    tab_manual, tab_csv = st.tabs(["Ввод вручную", "Загрузка CSV"])
    
    # =========================================================
    # ВКЛАДКА 1: ВВОД ВРУЧНУЮ
    # =========================================================
    with tab_manual:
        # Создаем форму, чтобы избежать пересчета модели при каждом изменении ползунка
        with st.form("manual_input_form"):
            st.info("Для более точных прогнозов важно вбивать корретный формат признаков для модели. Следуйте подсказкам (вопросительный знак в верхнем углу)")
                
            st.subheader("Основные характеристики")
            
            col1, col2 = st.columns(2)
            
            with col1:
                # 1. name
                name_input = st.text_input(
                    "Название автомобиля (name)", 
                    value="Maruti Swift",
                    help="**Важно:** название авто должно начинаться с бренда (марки), например: 'Maruti Swift', 'Hyundai i20', 'Honda City'."
                )
                
                # 2. year
                year_input = st.slider("Год выпуска (year)", min_value=1995, max_value=2020, value=2015, step=1)
                
                # 3. km_driven
                km_input = st.number_input("Пробег (km_driven), км", min_value=0, max_value=1000000, value=50000, step=1000)
                
                # 8. mileage
                mileage_input = st.slider("Расход топлива (mileage), км/л", min_value=0.0, max_value=50.0, value=18.0, step=0.1)
                
                # 9. engine
                engine_input = st.number_input("Объём двигателя (engine), см³", min_value=0, max_value=4000, value=1200, step=50)

                seats_input = st.slider("Количество мест (seats)", min_value=2, max_value=14, value=5, step=1)
                
            with col2:
                # 4. fuel
                fuel_input = st.selectbox("Тип топлива (fuel)", options=['Diesel', 'Petrol', 'LPG', 'CNG', 'Electric', 'Иное'])
                
                # 5. seller_type
                seller_input = st.selectbox("Тип продавца (seller_type)", options=['Individual', 'Dealer', 'Trustmark Dealer', 'Иное'])
                
                # 6. transmission
                trans_input = st.selectbox("Коробка передач (transmission)", options=['Manual', 'Automatic', 'Иное'])
                
                # 7. owner
                owner_input = st.selectbox("Владелец (owner)", options=['First Owner', 'Second Owner', 'Third Owner', 'Fourth & Above Owner', 'Test Drive Car', 'Иное'])
                
                # 10. max_power
                power_input = st.slider("Мощность (max_power), л.с.", min_value=0, max_value=400, value=80, step=5)
                
                # 11. torque
                torque_input = st.text_input(
                    "Крутящий момент (torque)", 
                    value="190Nm@2000rpm",
                    help="Формат: 'ЧислоNm@ Числоrpm'. Примеры: '190Nm@2000rpm', '250Nm@1500-3000rpm', '12.5@2000rpm'",
                    max_chars=15
                )
                
            
            st.markdown("---")
            submit_btn = st.form_submit_button("💰 Рассчитать стоимость",  use_container_width=True)

        # Обработка нажатия кнопки
        if submit_btn:
            # Собираем введенные данные в DataFrame (ровно те же колонки, что были в X_train_raw)
            input_df = pd.DataFrame([{
                'name': name_input,
                'year': year_input,
                'km_driven': km_input,
                'fuel': fuel_input,
                'seller_type': seller_input,
                'transmission': trans_input,
                'owner': owner_input,
                'mileage': mileage_input,
                'engine': engine_input,
                'max_power': power_input,
                'torque': torque_input,
                'seats': seats_input
            }])
            
            try:
                # Предсказание
                pred_price = model.predict(input_df)[0]
                
                # Вывод результата
                st.success("Расчет завершен!")
                st.metric(
                    label="Прогнозируемая стоимость", 
                    value=f"{pred_price:,.0f} руб."
                )
            except Exception as e:
                st.error(f"Ошибка при предсказании: {e}")

    # =========================================================
    # ВКЛАДКА 2: ЗАГРУЗКА CSV
    # =========================================================
    with tab_csv:
        st.subheader("Загрузите файл с данными")
        st.markdown("""
            Файл должен быть в формате CSV и содержать **исходные** колонки:
            `name, year, km_driven, fuel, seller_type, transmission, owner, mileage, engine, max_power, torque, seats`.
        """)
        
        uploaded_file = st.file_uploader("Выберите CSV-файл", type=["csv"])
        
        if uploaded_file is not None:
            try:
                # Читаем файл
                df_upload = pd.read_csv(uploaded_file)
                
                st.write("Предпросмотр загруженных данных:")
                st.dataframe(df_upload.head(5))
                
                # Проверка на наличие нужных колонок
                required_cols = ['name', 'year', 'km_driven', 'fuel', 'seller_type', 
                                 'transmission', 'owner', 'mileage', 'engine', 'max_power', 'torque', 'seats']
                missing_cols = [c for c in required_cols if c not in df_upload.columns]
                
                if missing_cols:
                    st.error(f"В файле не хватает следующих колонок: {missing_cols}")
                else:
                    if st.button("💰 Сделать предсказания для всех", use_container_width=True):
                        with st.spinner("Модель считает цены..."):
                            # Предсказание
                            preds = model.predict(df_upload)
                            
                            # Добавляем предсказания в таблицу
                            df_upload['predicted_price'] = preds
                            
                            st.success("Предсказание успешно выполнено!")
                            st.dataframe(df_upload[['name', 'year', 'predicted_price']])
                            
                            # Кнопка для скачивания
                            csv_out = df_upload.to_csv(index=False).encode('utf-8')
                            st.download_button(
                                label="📥 Скачать результат (CSV)",
                                data=csv_out,
                                file_name="predictions.csv",
                                mime="text/csv"
                            )
            except Exception as e:
                st.error(f"Ошибка при чтении или обработке файла: {e}")
# =========================================================
# 4. РАЗДЕЛ «Веса модели»
# =========================================================
elif page == "🧮 Веса модели":
    st.header("🧮 Важность признаков")
    st.markdown("""
        Модель `HuberRegressor` обучена на стандартизованных данных, поэтому 
        **чем больше коэффициент по модулю, тем сильнее признак влияет на цену**.
        
        *Положительные веса (красные) — увеличивают цену. Отрицательные (синие) — уменьшают.*
    """)
    
    model = load_model()
    
    # 1. Достаем шаги пайплайна
    fitted_pipeline = model.regressor_
    fitted_preprocessor = fitted_pipeline.named_steps['preprocessor']
    fitted_regressor = fitted_pipeline.named_steps['regressor']
    
    # 2. Получаем имена и веса
    feature_names = fitted_preprocessor.get_feature_names_out()
    coefficients = fitted_regressor.coef_
    
    coef_df = pd.DataFrame({'feature': feature_names, 'coef': coefficients})
    
    # 3. Очистка названий (жесткая)
    # Собираем список всех возможных базовых признаков
    base_features = sorted(list(df_train.columns), key=len, reverse=True)

    def clean_feature_name(name):
        # Убираем все известные префиксы
        name = name.replace('num_pipeline_', '').replace('cat_pipeline_', '')
        name = name.replace('scaler_', '').replace('ohe_', '')
        # Убираем ведущие подчеркивания
        name = name.lstrip('_')
        # Проверяем, с какого базового признака начинается строка
        for base in base_features:
            if name.startswith(base):
                if name != base:
                    cat_val = name[len(base)+1:]
                    return f"{base}: {cat_val}"
                return name
        return name
    coef_df['clean_feature'] = coef_df['feature'].apply(clean_feature_name)
    
    # 4. Переводим на русский
    def humanize_name(name):
        # Обрабатываем OHE признаки (например, "brand: lexus")
        if ': ' in name:
            col, cat = name.split(': ', 1)
            human_col = FEATURE_NAMES.get(col, col)
            return f"{human_col}: {cat.capitalize()}"
        # Обрабатываем числовые и FE-признаки
        else:
            fe_names = {
                'year_sq': 'Год выпуска (квадрат)',
                'age': 'Возраст авто (лет)',
                'power_per_liter': 'Удельная мощность',
                'km_per_year': 'Пробег в год',
                'inverse_km': 'Обратный пробег (1/км)'
            }
            return fe_names.get(name, FEATURE_NAMES.get(name, name))

    coef_df['display_name'] = coef_df['clean_feature'].apply(humanize_name)
    
    # 5. Сортируем по модулю веса и берем ТОП-20
    top_n = 15
    top_features = coef_df.reindex(coef_df['coef'].abs().sort_values(ascending=False).index).head(top_n)
    
    # Сортируем для графика по возрастанию
    top_features = top_features.sort_values(by='coef', ascending=True)
    
    # 6. Строим график
    fig, ax = plt.subplots(figsize=(12, 9))
    
    colors = ['#e74c3c' if x > 0 else '#3498db' for x in top_features['coef']]
    
    bars = ax.barh(top_features['display_name'], top_features['coef'], 
                    color=colors, edgecolor='black', alpha=0.8)
    
    # Подписи со значениями
    for bar, val in zip(bars, top_features['coef']):
        offset = 0.005 if val > 0 else -0.005
        ha = 'left' if val > 0 else 'right'
        label_text = f"{val:+.3f}"
        
        ax.text(val + offset, bar.get_y() + bar.get_height()/2, 
                label_text, va='center', ha=ha, fontsize=10, fontweight='bold')
    
    ax.axvline(0, color='black', linewidth=0.8, linestyle='--')
    ax.set_xlabel("Коэффициент β (влияние на логарифм цены)", fontsize=12)
    ax.set_title(f"Топ-{top_n} самых важных признаков (по модулю веса)", fontsize=14, pad=15)
    
    plt.tight_layout()
    st.pyplot(fig)
    
    # 7. Полная таблица
    with st.expander("Показать полную таблицу весов (все признаки)"):
        display_df = coef_df[['display_name', 'coef']].rename(
            columns={'display_name': 'Признак', 'coef': 'Вес (β)'}
        ).sort_values(by='Вес (β)', key=abs, ascending=False)
        
        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True,
        )