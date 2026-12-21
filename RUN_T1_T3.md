# تشغيل المشروع من T1 إلى T3 واختبارات T3

كل الأوامر تُنفَّذ **من جذر المشروع** (المجلد الذي فيه `main.py` و`common` و`t1` و`t2` و`t3_recognition`).

```powershell
cd "E:\...\Augmented-Reality-Word-Search-CV"
pip install numpy opencv-python        # مرة واحدة (لتشغيل pytest أيضاً: pip install pytest)
```

---

## 1) ملف الكلمات

T3 يبحث عن الكلمات المكتوبة تحت الشبكة، لذلك لا بد من ملف نصي **كلمة في كل سطر** بحروف إنجليزية كبيرة (A–Z) وبنفس إملاء الورقة.

```text
CAMERA
FILTER
KERNEL
```

- الملف الافتراضي الذي يقرأه `main.py` هو `data/words.txt` (الثابت `WORDS_PATH` في `common/config.py`).
- مع `run_pipeline.py` يمكنك تحديد أي ملف بـ `--words`، مثل `--words data/words13.txt`.
- الكلمة التي ليست في الشبكة تبقى "غير موجودة"، وهذا سلوك صحيح وليس خطأ.

---

## 2) تشغيل الـ pipeline كاملاً (T1 ثم T2 ثم T3) مع نافذة

```powershell
python main.py
```

- مصدر الصورة هو `VIDEOSOURCE_DIR[0]` في `common/config.py`: `"0"` للكاميرا، أو مسار صورة، أو مجلد صور، أو ملف فيديو.
- يقرأ الكلمات من `WORDS_PATH`. إن لم يوجد الملف يطبع `Words file not found` ويتوقف.
- المفاتيح: `ESC` أو `q` للخروج، و`Space` إيقاف مؤقت، و`r` إعادة، و`s` لقطة، و`d` وضع التصحيح.
- الشريط العلوي يعرض الحالة: `READ` (قُرئت الشبكة)، `BLURRY` (إطار ضبابي تجاوزه T3)، `SEARCH` (لم تُوجد شبكة بعد).
- يعيد T3 قراءة الشبكة كل 15 إطاراً (`T3_REREAD_EVERY_FRAMES`) ويحتفظ بأفضل قراءة.

---

## 3) تشغيل الـ pipeline بأداة التجربة `run_pipeline.py`

هذا الأنسب لاختبار الصور لأن لكل صورة ملف كلماتها وتُحفَظ المخرجات.

```powershell
# صورة واحدة، مع حفظ الصورة المعلّمة والشبكة المصححة، بلا نافذة
python run_pipeline.py --source imgs/1_solution.png --words data/words1,2.txt --save results/pipeline --no-gui --print-letters

# مجلد كامل من الصور (كلها بنفس ملف الكلمات)
python run_pipeline.py --source imgs --words data/words.txt --save results/pipeline --no-gui

# ملف فيديو (أول 200 إطار)
python run_pipeline.py --source video.mp4 --words data/words.txt --save results/pipeline --no-gui --max-frames 200

# الكاميرا (ESC أو q للخروج)
python run_pipeline.py --source 0 --words data/words.txt

# قراءة الإطارات الضبابية أيضاً (للاختبار فقط)
python run_pipeline.py --source imgs/1_solution.png --words data/words.txt --ignore-blur --no-gui
```

| الخيار | معناه |
|---|---|
| `--source` | صورة، أو مجلد صور، أو فيديو، أو رقم الكاميرا (`0`) |
| `--words` | ملف الكلمات (الافتراضي `WORDS_PATH`) |
| `--save` | مجلد حفظ `frame_XXXX.png` (الصورة المعلّمة) و`frame_XXXX_warped.png` (الشبكة التي يقرؤها T3) |
| `--no-gui` | بلا نوافذ |
| `--print-letters` | يطبع الحروف التي قرأها T3 معدولةً (upright) |
| `--ignore-blur` | لا يتجاوز الإطارات الضبابية |
| `--max-frames N` | يتوقف بعد N إطاراً |

### كيف تقرأ سطر الطباعة

```text
[1] T2: grid 10x10 | T3: orientation 1, found 6/6, unreadable cells 0 | T1 4 | T2 17 | T3 43 ms
```

- `grid 10x10`: حجم الشبكة الذي وجده T2 (صفوف × أعمدة).
- `orientation 1`: عدد اللفّات (90° عكس عقارب الساعة) التي تجعل الورقة معتدلة.
- `found 6/6`: عدد الكلمات التي وُجدت من قائمة الكلمات.
- `unreadable cells`: الخلايا التي لم يستطع T3 قراءتها (تظهر "؟").
- الأزمنة: ملّي ثانية لكل مرحلة.

وفي الصورة المعلّمة: خط ملوّن = كلمة وُجدت، **خط برتقالي = وُجدت مع شك**، وفي قائمة الكلمات `[x]` وُجدت و`[?]` وُجدت مع شك و`[ ]` لم توجد.

### ماذا يفعل كل جزء إن أردت تشغيل مرحلة وحدها

```powershell
python -m pytest -s tests/test_t1.py                  # اختبارات T1 (من README المشروع)
python tests/t2/run_detector_on_samples.py            # كاشف الشبكة T2 على العينات
```

---

## 4) اختبارات T3

اختبارات T3 كلها في المجلد `tests/t3/`:

| الملف | ما يغطيه |
|---|---|
| `test_t3.py` | الوحدات: العقد مع T2/T5 والاتجاه والبحث والبحث المتسامح وقراءة الخلايا وتنظيف الشبكة وقواعد المسموح والممنوع |
| `test_t3_extra.py` | تجارب إضافية: إضاءة وضبابية شديدتان، والكلمات المتقاطعة والمعكوسة والمتماثلة في كل الاتجاهات، والبحث المتسامح مقابل الصارم مع خلية محجوبة، وزمن شبكة كبيرة |
| `test_t3_integration.py` | T1 ثم T2 ثم T3 معاً على صور بمنظور، وسلوك `T3Recognizer` |
| `synthetic_data.py` | مولّد الشبكات الاصطناعية (ليس اختباراً بل أداة مساعدة) |

```powershell
# كل اختبارات T3 (الأمر الأساسي)
python -m unittest tests.t3.test_t3 tests.t3.test_t3_extra tests.t3.test_t3_integration -v

# النتيجة المتوقعة في النهاية:
#   Ran 61 tests in ...s
#   OK
```

```powershell
# بالاكتشاف التلقائي لكل ملفات test_*.py في المجلد
python -m unittest discover -s tests/t3 -t . -p "test_*.py" -v

# باستخدام pytest
python -m pytest tests/t3 -q

# ملف واحد
python -m unittest tests.t3.test_t3 -v
python -m unittest tests.t3.test_t3_integration -v

# صنف واحد أو اختبار واحد
python -m unittest tests.t3.test_t3.GridCleanupTests -v
python -m unittest tests.t3.test_t3.EngineTests.test_palindrome_is_one_occurrence -v
```
