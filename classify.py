import os
from services.ocr_service import process_document_ocr

for folder in ['images/unamed/unamed_approveed', 'images/unamed/unamed_not_appproved']:
    print(f'\n--- {folder} ---')
    for i in range(1, 11):
        filename = f'document_{i}.png'
        src_path = os.path.join(folder, filename)
        if not os.path.exists(src_path): continue
        text = process_document_ocr(src_path, 'Unknown')
        print(f'{filename}: {text[:150].replace(chr(10), " ")}')
