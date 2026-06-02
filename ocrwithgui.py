import os
import sys
import datetime
import cv2
import numpy as np
import pytesseract
from pytesseract import Output
from pdf2image import convert_from_bytes
from logger import logger
import tkinter as tk
from tkinter import filedialog, scrolledtext, messagebox
from threading import Thread

os.environ["QT_QPA_PLATFORM"] = "xcb"
# Указываем путь к Tesseract 4
tesseract_path = "/home/zheka/new/PycharmProjects/teach_tesserasseract/sub_modules/tesseract4_project/bin/tesseract"

# Проверяем, что файл существует
if os.path.exists(tesseract_path):
    pytesseract.pytesseract.tesseract_cmd = tesseract_path
else:
    print(f"Tesseract не найден по пути: {tesseract_path}")
    # Попробуем найти в системе
    pytesseract.pytesseract.tesseract_cmd = "tesseract"

# Устанавливаем переменные окружения
os.environ[
    'TESSDATA_PREFIX'] = "/home/zheka/new/PycharmProjects/teach_tesserasseract/sub_modules/tesseract-4.1.0/tessdata"
os.environ[
    'LD_LIBRARY_PATH'] = "/home/zheka/new/PycharmProjects/teach_tesserasseract/sub_modules/tesseract4_project/lib"


class OCRProcessor:
    def __init__(self, dpi=300, lang="rus", psm=6, min_area_ratio=0.0005, width_tolerance=0.3,
                 save_images=False, save_dir=None, use_advanced=True,
                 kernel_width=50, kernel_height=30, dilation_iterations=3,
                 debug=False, production_mode=True):
        self.dpi = dpi
        self.lang = lang
        self.psm = psm
        self.min_area_ratio = min_area_ratio
        self.width_tolerance = width_tolerance
        self.save_images = save_images
        self.save_dir = save_dir or "ocr_debug"
        self.use_advanced = use_advanced
        self.kernel_width = kernel_width
        self.kernel_height = kernel_height
        self.dilation_iterations = dilation_iterations
        self.debug = debug
        self.production_mode = production_mode
        if self.save_images or not self.production_mode:
            os.makedirs(self.save_dir, exist_ok=True)

    def pdf_to_images(self, pdf_bytes):
        try:
            pil_images = convert_from_bytes(pdf_bytes, dpi=self.dpi)
            images = [np.array(img) for img in pil_images]
            logger.debug(f"PDF преобразован в {len(images)} изображений")
            return images
        except Exception as e:
            logger.error(f"Ошибка конвертации PDF: {e}")
            return []

    def preprocess_image(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        sharpen_kernel = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]])
        sharpened = cv2.filter2D(gray, -1, sharpen_kernel)
        binary = cv2.adaptiveThreshold(sharpened, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                       cv2.THRESH_BINARY_INV, 11, 2)
        return binary

    def is_likely_drawing(self, roi, block_info=None):
        """Возвращает True, если блок содержит много линий/контуров (чертёж)."""
        if roi.size == 0:
            return False
        h, w = roi.shape[:2]
        area_total = h * w
        if area_total == 0:
            return False

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        large_contour_area = sum(cv2.contourArea(c) for c in contours if cv2.contourArea(c) > 50)
        contour_ratio = large_contour_area / area_total

        lines = cv2.HoughLinesP(binary, rho=1, theta=np.pi / 180, threshold=30,
                                minLineLength=max(5, min(w, h) // 10), maxLineGap=3)
        line_mask = np.zeros_like(binary)
        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line[0]
                cv2.line(line_mask, (x1, y1), (x2, y2), 255, 2)
        hough_ratio = cv2.countNonZero(line_mask) / area_total

        gray_float = np.float32(gray)
        dst = cv2.cornerHarris(gray_float, blockSize=2, ksize=3, k=0.04)
        dst = cv2.dilate(dst, None)
        corners = np.argwhere(dst > 0.01 * dst.max())
        corner_ratio = len(corners) / area_total

        reasons = []
        if contour_ratio > 0.3:
            reasons.append(f"contour_ratio={contour_ratio:.3f}")
        if hough_ratio > 0.02:
            reasons.append(f"hough_ratio={hough_ratio:.3f}")
        if corner_ratio > 0.1:
            reasons.append(f"corner_ratio={corner_ratio:.3f}")
        if contour_ratio > 0.15 and hough_ratio > 0.01:
            reasons.append(f"contour+hough ({contour_ratio:.3f}, {hough_ratio:.3f})")

        if reasons:
            if self.debug and block_info:
                print(f"  Блок {block_info} отброшен как чертёж: {', '.join(reasons)}")
            return True
        return False

    def detect_text_blocks(self, image):
        img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        binary = self.preprocess_image(img_rgb)

        data = pytesseract.image_to_data(img_rgb, lang=self.lang, output_type=Output.DICT,
                                         config=f'--psm {self.psm}')

        mask = np.zeros_like(binary)
        for i in range(len(data["level"])):
            if data["text"][i].strip():
                x, y, w, h = data["left"][i], data["top"][i], data["width"][i], data["height"][i]
                mask[y:y + h, x:x + w] = 255

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (self.kernel_width, self.kernel_height))
        dilated = cv2.dilate(mask, kernel, iterations=self.dilation_iterations)

        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return []

        min_area = image.shape[0] * image.shape[1] * self.min_area_ratio
        if self.debug:
            print(f"min_area = {min_area:.0f} (изображение {image.shape[1]}x{image.shape[0]})")
        text_blocks = []
        for idx, contour in enumerate(contours):
            area = cv2.contourArea(contour)
            x, y, w, h = cv2.boundingRect(contour)
            if area < min_area:
                if self.debug:
                    print(f"  Блок #{idx} ({w}x{h}) отброшен: площадь {area:.0f} < {min_area:.0f}")
                continue
            roi = image[y:y + h, x:x + w]
            if self.use_advanced and self.is_likely_drawing(roi, block_info=f"#{idx} ({w}x{h})"):
                continue
            text_blocks.append({
                "bbox": (x, y, w, h),
                "area": area,
                "width": w,
                "height": h,
                "aspect_ratio": w / h if h > 0 else 0,
            })
        if self.debug:
            print(f"Найдено {len(text_blocks)} текстовых блоков из {len(contours)} контуров")
        return text_blocks

    def sort_blocks_correctly(self, text_blocks):
        """Сортировка блоков сверху вниз, при равном Y — справа налево."""
        return sorted(text_blocks, key=lambda block: (block['bbox'][1], -block['bbox'][0]))

    def find_main_blocks_by_width(self, text_blocks, width_tolerance=None):
        if not text_blocks:
            return [], None
        if width_tolerance is None:
            width_tolerance = self.width_tolerance
        widths = [b['width'] for b in text_blocks]
        median_width = np.median(widths)
        min_width = median_width * (1 - width_tolerance)
        max_width = median_width * (1 + width_tolerance)
        if self.debug:
            print(f"Медианная ширина блоков: {median_width:.0f}, допуск: {min_width:.0f}-{max_width:.0f}")
            for i, b in enumerate(text_blocks):
                status = "✓" if min_width <= b['width'] <= max_width else "✗"
                print(f"  Блок {i}: {b['width']}x{b['height']} {status}")
        matching_blocks = [b for b in text_blocks if min_width <= b['width'] <= max_width]
        if self.debug:
            print(f"Основных блоков: {len(matching_blocks)} из {len(text_blocks)}")
        return matching_blocks, None

    def extract_text_from_block(self, image, block_bbox):
        x, y, w, h = block_bbox
        block_image = image[y:y + h, x:x + w]
        config = r'--psm 6 -c preserve_interword_spaces=1'
        return pytesseract.image_to_string(block_image, lang=self.lang, config=config).strip()

    def clean_text(self, text):
        if not text:
            return ""

        # Замена $ на 3
        text = text.replace('$', '3')
        text = text.replace('!', '|')
        text = text.replace('&', '4')

        lines = [line.strip() for line in text.split('\n') if line.strip()]
        cleaned_lines = []
        current_paragraph = []
        for line in lines:
            if line.endswith(('.', ':', ';')) or len(line) < 50:
                if current_paragraph:
                    current_paragraph.append(line)
                    cleaned_lines.append(' '.join(current_paragraph))
                    current_paragraph = []
                else:
                    cleaned_lines.append(line)
            else:
                current_paragraph.append(line)
        if current_paragraph:
            cleaned_lines.append(' '.join(current_paragraph))
        return '\n'.join(cleaned_lines)

    def filter_technical_requirements(self, text, selection_keywords=None, exclude_keywords=None):
        if not text:
            return ""
        if selection_keywords is None:
            selection_keywords = []
        if exclude_keywords is None:
            exclude_keywords = []
        lines = text.splitlines()
        filtered = []
        for line in lines:
            if exclude_keywords and any(kw.lower() in line.lower() for kw in exclude_keywords):
                continue
            if selection_keywords:
                if any(kw.lower() in line.lower() for kw in selection_keywords):
                    filtered.append(line)
            else:
                filtered.append(line)
        return '\n'.join(filtered)

    def extract_text(self, pdf_bytes):
        images = self.pdf_to_images(pdf_bytes)
        if not images:
            return ""
        full_text = []
        for page_idx, image in enumerate(images):
            if self.debug:
                print(f"\n--- Страница {page_idx + 1} ---")
            text_blocks = self.detect_text_blocks(image)
            if not text_blocks:
                continue
            main_blocks, _ = self.find_main_blocks_by_width(text_blocks)
            if not main_blocks:
                main_blocks = text_blocks
            sorted_blocks = self.sort_blocks_correctly(main_blocks)
            page_text = []
            for block_info in sorted_blocks:
                block_text = self.extract_text_from_block(image, block_info['bbox'])
                cleaned = self.clean_text(block_text)
                if cleaned:
                    page_text.append(cleaned)
            if page_text:
                full_text.append('\n'.join(page_text))

            # Сохраняем размеченное изображение, если не продакшн
            if not self.production_mode or self.save_images:
                result_image = image.copy()
                for i, block in enumerate(sorted_blocks):
                    x, y, w, h = block['bbox']
                    cv2.rectangle(result_image, (x, y), (x + w, y + h), (255, 0, 0), 3)
                    cv2.putText(result_image, f'{i + 1}', (x, y - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 0, 0), 3)
                save_path = os.path.join(self.save_dir, f"page_{page_idx + 1}_annotated.png")
                cv2.imwrite(save_path, result_image)
                logger.debug(f"Сохранено размеченное изображение: {save_path}")

        return '\n\n'.join(full_text)


# ======================= GUI ПРИЛОЖЕНИЕ =======================
class OCRApp:
    def __init__(self, root):
        self.root = root
        self.root.title("OCR распознавание технической документации")
        self.root.geometry("800x600")

        self.pdf_path = None

        # Создаем виджеты
        self.create_widgets()

    def create_widgets(self):
        # Верхняя панель с кнопками
        top_frame = tk.Frame(self.root)
        top_frame.pack(pady=10)

        self.btn_select = tk.Button(top_frame, text="Выбрать PDF файл", command=self.select_file, width=20)
        self.btn_select.pack(side=tk.LEFT, padx=5)

        self.btn_process = tk.Button(top_frame, text="Запустить распознавание", command=self.process_pdf, width=20,
                                     state=tk.DISABLED)
        self.btn_process.pack(side=tk.LEFT, padx=5)

        self.lbl_status = tk.Label(self.root, text="Выберите PDF файл", fg="blue")
        self.lbl_status.pack(pady=5)

        # Область для отображения текста
        self.text_area = scrolledtext.ScrolledText(self.root, wrap=tk.WORD, font=("Consolas", 10))
        self.text_area.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

    def select_file(self):
        file_path = filedialog.askopenfilename(filetypes=[("PDF files", "*.pdf")])
        if file_path:
            self.pdf_path = file_path
            self.lbl_status.config(text=f"Выбран файл: {os.path.basename(file_path)}")
            self.btn_process.config(state=tk.NORMAL)

    def process_pdf(self):
        if not self.pdf_path:
            return

        # Блокируем кнопки
        self.btn_select.config(state=tk.DISABLED)
        self.btn_process.config(state=tk.DISABLED)
        self.text_area.delete(1.0, tk.END)
        self.text_area.insert(tk.END, "Обработка файла... Пожалуйста, подождите.\n")
        self.lbl_status.config(text="Идет обработка...")

        # Запускаем в отдельном потоке
        thread = Thread(target=self.process, daemon=True)
        thread.start()

    def process(self):
        try:
            # Читаем файл
            with open(self.pdf_path, 'rb') as f:
                pdf_bytes = f.read()

            # Создаем процессор
            processor = OCRProcessor(
                dpi=300, lang="rus", psm=6,
                min_area_ratio=0.0005,
                width_tolerance=0.3,
                save_images=True, save_dir="results/ocr_debug",
                use_advanced=True,
                kernel_width=50, kernel_height=30,
                dilation_iterations=3,
                debug=False,
                production_mode=False
            )

            # Получаем изображения
            images = processor.pdf_to_images(pdf_bytes)
            if not images:
                self.root.after(0, self.show_error, "Не удалось извлечь изображения из PDF")
                return

            image = images[0]

            # Находим текстовые блоки
            text_blocks = processor.detect_text_blocks(image)
            if not text_blocks:
                self.root.after(0, self.show_error, "Текстовые блоки не найдены")
                return

            # Выделяем основные блоки
            main_blocks, _ = processor.find_main_blocks_by_width(text_blocks)
            if not main_blocks:
                main_blocks = text_blocks

            # Сортируем блоки
            sorted_main = processor.sort_blocks_correctly(main_blocks)

            # Собираем текст
            full_text = ""
            for block in sorted_main:
                text = processor.extract_text_from_block(image, block['bbox'])
                cleaned = processor.clean_text(text)
                if cleaned:
                    full_text += cleaned + "\n\n"

            # Сохраняем результаты
            os.makedirs("results", exist_ok=True)
            with open(os.path.join("results", "recognized_text.txt"), 'w', encoding='utf-8') as f:
                f.write(full_text)

            # Постобработка
            import re

            RUSSIAN_DICT = {
                'массовой', 'поверхности', 'поверхностей', 'маркировать', 'основному',
                'транспортирования', 'внутренних', 'предметов', 'сварочной',
                'расконсервировать', 'чистоту', 'заготовка', 'скруглений', 'обеспеч',
                'производить', 'заготовку', 'ультразвуком'
            }

            def levenshtein_distance(s1, s2):
                if len(s1) < len(s2):
                    return levenshtein_distance(s2, s1)
                if len(s2) == 0:
                    return len(s1)
                previous_row = list(range(len(s2) + 1))
                for i, c1 in enumerate(s1):
                    current_row = [i + 1]
                    for j, c2 in enumerate(s2):
                        insertions = previous_row[j + 1] + 1
                        deletions = current_row[j] + 1
                        substitutions = previous_row[j] + (c1 != c2)
                        current_row.append(min(insertions, deletions, substitutions))
                    previous_row = current_row
                return previous_row[-1]

            def fix_word(word):
                if len(word) < 3 or not word[0].isalpha():
                    return word
                word_lower = word.lower()
                if word_lower in RUSSIAN_DICT:
                    return word
                best_match = None
                best_dist = 3
                for dict_word in RUSSIAN_DICT:
                    if abs(len(word_lower) - len(dict_word)) > 2:
                        continue
                    dist = levenshtein_distance(word_lower, dict_word)
                    if word_lower[0] == dict_word[0]:
                        dist -= 0.5
                    if dist < best_dist:
                        best_dist = dist
                        best_match = dict_word
                    if best_dist <= 1:
                        break
                if best_match and best_dist <= 2:
                    if word.isupper():
                        return best_match.upper()
                    elif word.istitle():
                        return best_match.capitalize()
                    return best_match
                return word

            def process_text(text):
                lines = text.split('\n')
                result_lines = []
                for line in lines:
                    words = re.findall(r'([A-Za-zА-Яа-яёЁ]+(?:-[A-Za-zА-Яа-яёЁ]+)?)|([^\s]+)', line)
                    new_words = []
                    for w_tuple in words:
                        w = w_tuple[0] if w_tuple[0] else w_tuple[1]
                        if w and w[0].isalpha():
                            new_words.append(fix_word(w))
                        else:
                            new_words.append(w)
                    result_line = ' '.join(new_words)
                    result_line = re.sub(r'\s+([.,!?;:])', r'\1', result_line)
                    result_lines.append(result_line)
                return '\n'.join(result_lines)

            final = process_text(full_text)

            with open(os.path.join("results", "final.txt"), 'w', encoding='utf-8') as f:
                f.write(final)

            # Показываем результат пользователю
            self.root.after(0, self.show_result, final)

        except Exception as e:
            self.root.after(0, self.show_error, str(e))

    def show_result(self, text):
        self.text_area.delete(1.0, tk.END)
        self.text_area.insert(tk.END, text)
        self.lbl_status.config(text="Готово! Результат сохранен в results/final.txt", fg="green")
        self.btn_select.config(state=tk.NORMAL)
        self.btn_process.config(state=tk.DISABLED)

    def show_error(self, error_msg):
        self.text_area.delete(1.0, tk.END)
        self.text_area.insert(tk.END, f"ОШИБКА:\n{error_msg}")
        self.lbl_status.config(text=f"Ошибка: {error_msg[:50]}", fg="red")
        self.btn_select.config(state=tk.NORMAL)
        self.btn_process.config(state=tk.DISABLED)


# ======================= ЗАПУСК =======================
if __name__ == "__main__":
    root = tk.Tk()
    app = OCRApp(root)
    root.mainloop()