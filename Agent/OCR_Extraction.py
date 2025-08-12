import os
import torch
import easyocr

def ocr_extractor(base_dir= r"D:\stage ai\test\dataset_test" ,output_dir = r"D:\stage ai\test\output_ocr test"):
    
# --- Setup ---
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print("Running OCR on:", device)

    reader = easyocr.Reader(
        lang_list=['en'],
        gpu=(device == 'cuda')
    )   

    os.makedirs(output_dir, exist_ok=True)  # Ensure output folder exists

    # --- Processing ---
    # List all PNG images in the flat base_dir
    image_files = [
        f for f in os.listdir(base_dir)
        if f.lower().endswith('.png') and os.path.isfile(os.path.join(base_dir, f))
    ]

    if not image_files:
        print(f"No PNG images found in {base_dir}")
    else:
        for img_file in image_files:
            img_path = os.path.join(base_dir, img_file)

            # OCR extraction
            result = reader.readtext(img_path, detail=0)  # detail=0 gives list of strings

            # Create corresponding txt filename
            txt_filename = os.path.splitext(img_file)[0] + ".txt"
            txt_path = os.path.join(output_dir, txt_filename)

            # Write OCR output to txt file
            with open(txt_path, 'w', encoding='utf-8') as f:
                for line in result:
                    f.write(line.strip() + '\n')

            print(f"OCR saved: {txt_filename}")

    print(f"✅ All OCR outputs saved in: {output_dir}")

ocr_extractor()