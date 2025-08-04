import pandas as pd
from PIL import Image
import os

def load_csv(file_path):
    df = pd.read_csv(file_path)
    print("\nLoaded CSV File:{file_path}--" )
    print("Shape:", df.shape)
    print("Columns:", df.columns.tolist())
    print(df.head())
    return df


def load_excel(file_path):
    xls = pd.ExcelFile(file_path)
    print("\nLoaded Excel File: {file_path}--")
    df=pd.read_excel(xls)
    print("Shape:", df.shape)
    print(df.head())
    return df

def load_image(file_path):
    img = Image.open(file_path)
    print("\nLoaded Image File: {file_path}--")
    print("Format:", img.format)
    print("Size:", img.size)
    print("Mode:", img.mode)
    img.show() 
    return img

csv_file = 'C:\\Users\\adith\\OneDrive\\Desktop\\MLP LAB\\Sample_CS.csv'
excel_file = 'C:\\Users\\adith\\OneDrive\\Desktop\\MLP LAB\\Sample.xlsx'
image_file = 'C:\\Users\\adith\\OneDrive\\Desktop\\MLP LAB\\photo_2025-02-26_16-40-51.jpg'

if os.path.exists(csv_file):
    load_csv(csv_file)

else:
    print(f"CSV file not found: {csv_file}")

if os.path.exists(excel_file):
    load_excel(excel_file)

else:
    print(f"Excel file not found: {excel_file}")

if os.path.exists(image_file):
    load_image(image_file)

else:
    print(f"Image file not found: {image_file}")    