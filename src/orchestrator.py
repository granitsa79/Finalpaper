import os
import json
from dotenv import load_dotenv

# Загружаем ключ из .env (для запуска в Codespaces или локально)
load_dotenv()

from agents import (
    searcher_agent,
    critic_agent,
    structurer_agent,
    synthesizer_agent
)


def main():
    # ========== ВХОДНЫЕ ДАННЫЕ ==========
    # Замените эти тексты на реальные аннотации/фрагменты статей.
    # Для демонстрации достаточно 2–3 коротких текстов.
    articles = [
        """
        Статья 1. "Оценка финансовой устойчивости регионов с помощью градиентного бустинга".
        Цель: построить модель прогнозирования финансовой устойчивости регионов РФ.
        Данные: Росстат, 2015–2022 гг., 85 регионов.
        Методы: XGBoost, Random Forest.
        Метрики: ROC-AUC = 0.87, F1 = 0.82.
        Выводы: градиентный бустинг показывает лучшие результаты по сравнению с логистической регрессией.
        Ограничения: не учтены макроэкономические шоки.
        """,
        """
        Статья 2. "Машинное обучение для анализа устойчивости региональных бюджетов".
        Цель: кластеризация регионов по уровню финансовой устойчивости.
        Данные: открытые данные Минфина, 2018–2023 гг.
        Методы: K-means, PCA.
        Метрики: silhouette score = 0.65.
        Выводы: выделено 4 кластера регионов с разным уровнем устойчивости.
        Ограничения: малая выборка, отсутствие валидации на временных рядах.
        """
    ]

    print("=" * 60)
    print("ЗАПУСК МУЛЬТИАГЕНТНОЙ СИСТЕМЫ")
    print("=" * 60)

    # ========== ШАГ 1: ПОИСКОВИК ==========
    print("\n[Агент 1: Поисковик] Передаю статьи в обработку...")
    found_articles = searcher_agent(articles)
    print(f"Найдено статей: {len(found_articles)}")

    # ========== ШАГ 2: КРИТИК ==========
    print("\n[Агент 2: Критик источников] Оцениваю качество...")
    critic_results = []
    for i, article in enumerate(found_articles):
        print(f"  Оцениваю статью {i+1}...")
        result = critic_agent(article)
        critic_results.append(result)
        print(f"  Результат: {result[:150]}...")

    # ========== ШАГ 3: СТРУКТУРИЗАТОР ==========
    print("\n[Агент 3: Структуризатор] Извлекаю ключевые поля...")
    structured_results = []
    for i, article in enumerate(found_articles):
        print(f"  Структурирую статью {i+1}...")
        result = structurer_agent(article)
        structured_results.append(result)
        print(f"  JSON: {result[:200]}...")

    # ========== ШАГ 4: СИНТЕЗАТОР ==========
    print("\n[Агент 4: Синтезатор и наставник] Готовлю аналитический отчёт...")
    # Объединяем все структурированные данные в один текст для синтезатора
    combined = "\n\n".join(structured_results)
    final_report = synthesizer_agent(combined)
    print("\n" + "=" * 60)
    print("ИТОГОВЫЙ ОТЧЁТ")
    print("=" * 60)
    print(final_report)

    # ========== СОХРАНЕНИЕ ЛОГОВ ==========
    # Сохраняем результаты в файлы (не .log, чтобы не игнорировались git)
    os.makedirs("logs", exist_ok=True)

    with open("logs/critic_results.md", "w", encoding="utf-8") as f:
        f.write("# Результаты агента «Критик источников»\n\n")
        for i, r in enumerate(critic_results):
            f.write(f"## Статья {i+1}\n\n{r}\n\n")

    with open("logs/structured_results.json", "w", encoding="utf-8") as f:
        # Пытаемся распарсить JSON, если не получается — сохраняем как текст
        try:
            parsed = [json.loads(r) for r in structured_results]
            json.dump(parsed, f, ensure_ascii=False, indent=2)
        except json.JSONDecodeError:
            f.write("[\n")
            for i, r in enumerate(structured_results):
                f.write(f'  {{"article_{i+1}": {json.dumps(r, ensure_ascii=False)}}},\n')
            f.write("]")

    with open("logs/final_report.md", "w", encoding="utf-8") as f:
        f.write("# Аналитический отчёт\n\n")
        f.write(final_report)

    print("\n✅ Логи сохранены в папку logs/")


if __name__ == "__main__":
    main()
