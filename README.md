# mlops-project предсказание цены Airbnb

Задача регрессии: предсказывание цены ('price') объявления по данным.
Данные лежат в S3 (bucket и key выдал преподаватель)

## Структура
- '01_read_data.ipynb' - чтение данных из S3
- '01_training.ipynb' - обучение модели
- '02_pipeline.ipynb' - sklearn Pipeline, сохранение 'models/model.pkl'

### Часть с докер я не смогла выполнить
