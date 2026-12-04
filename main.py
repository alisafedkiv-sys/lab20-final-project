"""main.py — полный конвейер обработки данных для ИИ."""

import os
import pandas as pd

from data_utils import generate_data, clean_data
from visual import make_plots
from model import (
    build_features,
    train_model,
    save_model,
    load_model,
    FEATURES
)


def main():

    # ЭТАП 1. Загрузка и очистка данных
    print("1. Загрузка данных...")

    df = generate_data()

    print(f"   Сырых строк: {len(df)}")

    df = clean_data(df)

    print(f"   Чистых строк: {len(df)}")

    # ЭТАП 2. Визуализация
    print("2. Визуализация...")

    make_plots(df)

    print("   График: results/pipeline_charts.png")

    # ЭТАП 3. Создание признаков и обучение
    print("3. Признаки и обучение...")

    df = build_features(df)

    model, acc, X_test, y_test = train_model(df)

    print(f"   Accuracy: {acc:.2f}")

    for name, c in zip(FEATURES, model.coef_[0]):
        print(f"   {name:>14}: {c:+.3f}")

    # Контрольный эксперимент: обучение без новых признаков
    original_features = ["age", "attendance", "homework"]

    X_original = df[original_features]
    y_original = df["passed"]

    from sklearn.model_selection import train_test_split
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score

    X_train_old, X_test_old, y_train_old, y_test_old = train_test_split(
        X_original,
        y_original,
        test_size=0.25,
        random_state=42,
        stratify=y_original
    )

    old_model = LogisticRegression(max_iter=1000)
    old_model.fit(X_train_old, y_train_old)

    old_acc = accuracy_score(
        y_test_old,
        old_model.predict(X_test_old)
    )

    print("   Accuracy без новых признаков:", round(old_acc, 2))

    # ЭТАП 4. Сохранение и загрузка модели
    print("4. Сохранение модели...")

    os.makedirs("results", exist_ok=True)

    save_model(model)

    model2 = load_model()

    # Предсказание для нового студента
    new_student = pd.DataFrame(
        [[20, 90, 80, 0.8, 72.0]],
        columns=FEATURES
    )

    prediction = model2.predict(new_student)[0]
    probability = model2.predict_proba(new_student)[0][1]

    print(
        f"   Новый студент: сдал={prediction}, "
        f"вероятность={probability:.2f}"
    )

    print("Конвейер завершён.")


if __name__ == "__main__":
    main()