# Slides

Hai bộ slide của nhóm ABNQ cho môn DDM501.22. Mỗi bộ có bản PDF để xem hoặc nộp, bản HTML mở được bằng trình duyệt, và mã nguồn của từng slide.

| Thư mục | Nội dung | Số slide | Ngôn ngữ |
|---|---|---|---|
| `final-project/` | Slide thuyết trình Final Project: bài toán, kiến trúc, pipeline MLflow, monitoring, CI/CD, Responsible AI, demo | 27 | Tiếng Việt |
| `lab1-lab2-report/` | Báo cáo cá nhân Lab 1 + Lab 2 (Hồ Khắc Bắc), theo bố cục team lab report | 27 | Tiếng Anh |

## Mỗi thư mục gồm

- `*.pdf`: bản PDF, mỗi trang một slide 1920×1080.
- `lab1-lab2-report/Lab1_Lab2_report_HoKhacBac.pptx`: bản PowerPoint của báo cáo cá nhân, mỗi slide là một ảnh 1920×1080 kèm ghi chú thuyết trình (chữ trên slide không sửa trực tiếp được).
- `index.html`: toàn bộ slide trên một trang, mở trực tiếp bằng trình duyệt (cần mạng để tải font Google).
- `slides/*.html`, `deck.css`, `deck.json`: mã nguồn từng slide, thứ tự slide nằm ở `order` trong `deck.json`. Ghi chú thuyết trình nằm trong thẻ `<aside>` của mỗi slide.
- `assets/`: ảnh dùng trong slide.

## Dựng lại PDF và HTML

```bash
pip install playwright && playwright install chromium
python docs/slides/build_slides.py docs/slides/final-project Final_Project_ABNQ_slides
python docs/slides/build_slides.py docs/slides/lab1-lab2-report Lab1_Lab2_report_HoKhacBac
```

Script ghép các slide theo `deck.json`, thay đường dẫn ảnh sang `assets/`, ghi `index.html` và in ra PDF. Script dùng Chrome ở `/usr/bin/google-chrome` nếu có, không thì dùng Chromium của Playwright.
