# Attentify - Платформа прикладного внимания

[Interactive study](https://danlikendy.github.io/attentify_project/) · Attentify explores the Transformer architecture. This example computes one row of scaled dot-product attention.

This is an exact calculation for one unmasked attention row. It does not load pretrained weights or explain a full model prediction.

**Attentify** — это интерактивная платформа для изучения и применения архитектуры Transformer, реализованной с нуля по статье "Attention Is All You Need"

## Что это такое?

Attentify — это не просто очередной ИИ-сервис, а **живой учебник** и **практический инструмент** для:

- **Изучения трансформеров** — визуализация механизма внимания в реальном времени
- **Прикладных задач** — резюмирование, перевод, упрощение текстов
- **Экспериментов** — настройка параметров модели и наблюдение за результатами
- **B2B интеграций** — API для корпоративных решений

## Уникальность проекта

- **Собственная реализация** — трансформер написан с нуля, без готовых библиотек  
- **Прозрачность** — видно, как работает внимание внутри модели  
- **Интерактивность** — можно менять параметры и сразу видеть результат  
- **Прикладность** — решает реальные бизнес-задачи  

## Архитектура

- **Backend**: Python + FastAPI + PyTorch
- **Frontend**: React + TypeScript + D3.js для визуализации
- **ML Core**: Собственная реализация Transformer
- **Database**: PostgreSQL для пользователей и проектов
- **Deployment**: Docker + Cloud (AWS/GCP)

## Быстрый старт

```bash
# Клонирование
git clone https://github.com/danlikendy/attentify_project.git
cd attentify_project

# Установка зависимостей
pip install -r requirements.txt

# Запуск
python -m uvicorn app.main:app --reload
```

## Монетизация

- **Freemium**: Базовые функции бесплатно, расширенные — по подписке
- **B2B**: SaaS-лицензии и white-label API
- **EdTech**: Образовательные пакеты для университетов

**Attentify** — где внимание становится видимым и понятным
