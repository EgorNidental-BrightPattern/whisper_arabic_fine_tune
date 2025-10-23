import pandas as pd
import os
import argparse

def analyze_dialect_distribution(dataset_path):
    """
    Анализирует и выводит распределение диалектов для обучающей,
    валидационной и тестовой выборок.

    Args:
        dataset_path (str): Путь к каталогу, содержащему CSV-файлы набора данных.
    """
    splits = ['train', 'valid', 'test']
    
    print(f"Анализ набора данных в каталоге: {dataset_path}\n")
    
    for split in splits:
        file_path = os.path.join(dataset_path, f'{split}.csv')
        
        print(f"--- Анализ {split}.csv ---")
        
        try:
            df = pd.read_csv(file_path)
            
            if 'SpeakerDialect' not in df.columns:
                print(f"Ошибка: столбец 'SpeakerDialect' не найден в {file_path}.")
                continue

            dialect_counts = df['SpeakerDialect'].value_counts()
            
            print("Распределение диалектов:")
            print(dialect_counts)
            print("\n")
            
        except FileNotFoundError:
            print(f"Ошибка: файл {file_path} не найден. Проверьте правильность пути к набору данных.")
        except Exception as e:
            print(f"Произошла ошибка при обработке {file_path}: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Анализ распределения диалектов в наборе данных SADA.")
    parser.add_argument("dataset_path", type=str, help="Путь к каталогу набора данных SADA (тот, что вывел скрипт download.py).")
    
    args = parser.parse_args()
    
    if not os.path.isdir(args.dataset_path):
        print(f"Ошибка: Указанный путь '{args.dataset_path}' не является каталогом или не существует.")
    else:
        analyze_dialect_distribution(args.dataset_path)
