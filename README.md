# 🌐 OmniWealth: Global Multi-Asset & Live Price Terminal

โปรเจกต์รายวิชา INI373 – แอปวิเคราะห์และติดตามพอร์ตการลงทุนหลายสินทรัพย์ทั่วโลก พร้อมราคาแบบเกือบเรียลไทม์

## ฟีเจอร์
- **Live Prices**: ราคา ETF หุ้นโลก พันธบัตร ทองคำ REIT คริปโต และ USD/THB (Yahoo Finance)
- **Risk Profile**: แบบประเมินความเสี่ยง 5 ข้อ -> 4 โปรไฟล์
- **Portfolio & Rebalance**: คำนวณมูลค่าเป็น THB และแผนซื้อ/ขายเทียบสัดส่วนเป้าหมาย
- **Projection**: จำลอง Monte Carlo (P10/P50/P90)

## โครงสร้างไฟล์
| ไฟล์ | หน้าที่ |
|---|---|
| `app.py` | หน้าเว็บ Streamlit |
| `portfolio_core.py` | ตรรกะหลัก (ทดสอบได้) |
| `funds_reference.csv` | รายการสินทรัพย์และสมมติฐาน |
| `INI373_OmniWealth.ipynb` | Notebook วิเคราะห์ |
| `test_logic.py` | unit test (`pytest`) |
| `.streamlit/config.toml` | ธีม |
| `outputs/` | ไฟล์ผลลัพธ์ |

## รันในเครื่อง
```bash
pip install -r requirements.txt
pytest -q
streamlit run app.py
```

## Deploy
1. Push ขึ้น GitHub
2. ไป https://share.streamlit.io -> New app -> เลือก repo, branch `main`, Main file `app.py`

> เพื่อการศึกษาเท่านั้น ไม่ใช่คำแนะนำการลงทุน
