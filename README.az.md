[English](README.md) | [Русский](README.ru.md) | **Azərbaycan dili**

# Bank Müştəri Axınının Proqnozlaşdırılması və Saxlama ROI-si

**Canlı Demo:** [İnteraktiv Streamlit panelini açın](https://bank-churn-prediction-murad-raiz.streamlit.app/)

Bu layihə bankın kredit kartı müştərilərindən hansılarının xidmətdən ayrılma (churn) ehtimalının yüksək olduğunu proqnozlaşdırır, SHAP vasitəsilə hər bir proqnozun əsas səbəblərini izah edir və müştəri saxlama kampaniyasının maliyyə baxımından sərfəli olub-olmadığını yoxlayır. Layihədə həmçinin interaktiv Streamlit paneli var: istifadəçi konkret müştərinin riskinə baxa və fərqli büdcə ssenarilərini yoxlaya bilər.

Layihədə Kaggle-dən götürülmüş `BankChurners.csv` məlumat dəsti istifadə olunub (10 127 müştəri, təxminən 16,1% axın).

## Biznes Problemi

Bank müştərini itirdikdə gələcək əməliyyatlardan və komissiyalardan gələn gəliri də itirir. Digər tərəfdən, saxlama təkliflərini (cashback, endirim, menecer zəngi) bütün müştərilərə göndərmək büdcəni onsuz da getməyəcək müştərilərə xərcləmək deməkdir.

Bu layihə üç praktiki suala cavab verir:
1. **Kim** kartdan istifadəni dayandırmağa yaxındır?
2. **Niyə** bu müştəri risk qrupuna düşüb?
3. **Kimə təklif göndərmək sərfəlidir** ki, kampaniya müsbət gəlir (ROI) versin?

## Məlumatlardan Əsas Nəticələr (EDA)

Modelləri öyrətməzdən əvvəl `notebooks/01_eda.ipynb` faylında məlumatları təhlil etdim:

- **Məlumatların həcmi və keyfiyyəti:** 10 127 müştəri, boş (missing) dəyər yoxdur, axın nisbəti 16,1%-dir (1 627 ayrılan və 8 500 aktiv müştəri). Siniflər balanssız olduğu üçün təkcə `accuracy` metrikası düzgün qiymətləndirmə vermir.
- **Məlumat sızması (data leakage) erkən tapıldı:** ilkin faylda hədəf dəyişəndən hazırlanmış iki `Naive_Bayes_Classifier_*` sütunu və müştəri ID-si (`CLIENTNUM`) var. Onlar saxlanılsa, model saxta ~99% dəqiqlik göstərər. `src/preprocessing.py` bu sütunları elə əvvəldə silir və bunu avtomatik yoxlayır.
- **Axının aydın davranış siqnalları:**
  - Ayrılan müştərilər daha az əməliyyat ediblər (median **43** qarşı **71**) və daha az xərcləyiblər (median **$2 329** qarşı **$4 100**).
  - Ayrılan müştərilərin **54,9%**-də dönər balans (`Total_Revolving_Bal`) **$0** olub, aktiv müştərilərdə isə bu göstərici **18,6%** olub.
  - Dəstək xidmətinə tez-tez müraciət güclü risk əlamətidir: axın **1,8%**-dən (0 müraciət) **20,2%**-ə (3 müraciət), **33,5%**-ə (5 müraciət) və 6 müraciət edənlərdə **100%**-ə (54/54) qalxıb.
  - 4-cü rübdə 1-ci rübə nisbətən əməliyyat aktivliyinin düşməsi (`Total_Ct_Chng_Q4_Q1`) və passiv ayların sayı (`Months_Inactive_12_mon`) da yüksək risklə əlaqəlidir.

## Problem Necə Həll Olunur

1. **Məlumatların hazırlanması və yeni əlamətlər (`src/preprocessing.py`):** sızma sütunları və ID silinir, `"Unknown"` kateqoriyası dəyişdirilmədən saxlanılır və sadə davranış əlamətləri əlavə edilir:
   - `avg_trans_amt` — orta əməliyyat məbləği;
   - `trans_per_month_tenure` — müştəri olunan hər aya düşən əməliyyat sayı;
   - `is_zero_revolving_bal` — dönər balansın sıfır olub-olmadığını göstərən əlamət;
   - `inactive_months_ratio` — təhlil üçün təmizlənmiş faylda saxlanılıb, amma model təlimindən çıxarılıb (çünki `Months_Inactive_12_mon` sütununun tam surətidir).
2. **Model təlimi və müqayisəsi (`src/train.py`):** məlumatlar stratifikasiya olunmuş 80/20 nisbətində bölünür (`8 101` təlim / `2 026` toxunulmamış test dəsti). Təlim hissəsində balanssızlıq nəzərə alınaraq 5 qatlı kross-validasiya ilə sadə baseline (`Logistic Regression`) və iki boosting modeli (`LightGBM`, `CatBoost`) müqayisə olunur.
3. **Eşik seçimi və izahlılıq (`src/evaluate.py`):** out-of-fold proqnozlar üzrə maksimum gəlir verən ehtimal həddi (threshold) seçilir, nəticə test dəstində yoxlanılır və SHAP qrafikləri yaradılır.
4. **İnteraktiv panel (`app.py`):** Streamlit tətbiqinin iki bölməsi var — tək bir müştərinin riskinə baxış (və ya məlumatları əl ilə daxil etmə), risk səviyyəsi (`Low / Medium / High`), SHAP üzrə ilk 3 səbəb və tövsiyə olunan addım; həmçinin xərcləri dəyişib nəticəni görmək üçün ROI simulyatoru.

## Model Nəticələri

Axın nisbəti cəmi 16,1% olduğu üçün əsas diqqət **PR-AUC** (balanssız məlumatda sinifləri ayırma keyfiyyəti) və **Recall** (real ayrılanların nə qədərini tuta bildiyimiz) göstəricilərinə yönəldilib.

Təlim dəstində 5 qatlı kross-validasiya nəticələri (`n = 8 101`):

| Model | PR-AUC | ROC-AUC | Recall | Precision | F1 |
| --- | --- | --- | --- | --- | --- |
| Logistic Regression (baseline) | 0.783 | 0.939 | 0.858 | 0.554 | 0.673 |
| LightGBM | 0.972 | 0.994 | 0.921 | 0.914 | 0.917 |
| CatBoost *(seçildi)* | 0.972 | 0.994 | 0.936 | 0.898 | 0.916 |

Yekun model olaraq `CatBoost` seçilib: onun Recall göstəricisi bir qədər yüksəkdir və nəticələri qatlar üzrə daha sabitdir.

Toxunulmamış test dəstində (`n = 2 026`, o cümlədən `325` ayrılan müştəri) CatBoost göstəriciləri:
- **PR-AUC:** `0.970`
- **ROC-AUC:** `0.994`

## Biznes Təsiri (Saxlama ROI-si)

Maliyyə effektini qiymətləndirmək üçün sadə nümunə fərziyyələri götürülüb:
- Bir müştəriyə təklif xərci: **$50**
- Müştərinin getməsi ilə itki: **$500**
- Saxlama nisbəti: təklif edilən real riskli müştərilərin **30%**-i qalır

Kross-validasiyada tapılan optimal hədd **0.415** olub. Test dəstində (`n = 2 026`) fərqli strategiyaların müqayisəsi:

| Strategiya | Hədəf Müştərilər | Recall | Kampaniya Xərci | Xalis Gəlir | ROI |
| --- | --- | --- | --- | --- | --- |
| Heç nə etməmək | 0 (0.0%) | 0.0% | $0 | $0 | 0.0% |
| Hamıya təklif göndərmək (`thr = 0.00`) | 2 026 (100.0%) | 100.0% | $101 300 | -$52 550 | -51.9% |
| Model, standart hədd (`0.50`) | 329 (16.2%) | 90.8% | $16 450 | +$27 800 | 169.0% |
| Model, seçilmiş hədd (`0.415`) | 350 (17.3%) | 92.3% | $17 500 | +$27 500 | 157.1% |

*Qeyd:* model sinifləri yaxşı ayırdığı üçün `0.415` və `0.50` hədləri demək olar ki, eyni xalis gəlir verir. `0.415` həddi bir az daha çox riskli müştərini tutur (92,3% qarşı 90,8%), lakin kampaniya xərci də bir qədər artır.

![Ehtimal həddinə görə xalis gəlir əyrisi](reports/figures/threshold_roi_curve.png)

## Müştərilər Niyə Ayrılır (SHAP İzahları)

Test dəsti üzrə SHAP təhlilinə görə axın proqnozuna ən çox təsir edən ilk 5 amil:
1. `Total_Trans_Ct` — ümumi əməliyyat sayı (azaldıqca risk artır)
2. `Total_Trans_Amt` — ümumi xərc məbləği
3. `Total_Revolving_Bal` — dönər balans ($0 olması güclü risk siqnalıdır)
4. `avg_trans_amt` — orta əməliyyat məbləği (yaradılmış əlamət)
5. `Total_Ct_Chng_Q4_Q1` — 4-cü və 1-ci rüblər arasında əməliyyat sayının dəyişməsi

![Qlobal SHAP xülasəsi](reports/figures/shap_summary.png)

Model tək bir müştərinin proqnozunu da izah edir, yəni menecer bu müştərinin məhz niyə risk qrupuna düşdüyünü görə bilər:

![Yüksək riskli müştəri üçün fərdi SHAP izahı](reports/figures/shap_individual_high_risk.png)

## Biznes Üçün Faydaları

- **Büdcəyə qənaət:** müştərilərin 100%-i əvəzinə təxminən **17%**-i ilə əlaqə saxlamaq test dəstində **-$52 550** zərəri təxminən **+$27 500 – $27 800** xalis gəlirə çevirir.
- **Erkən aşkarlama:** real ayrılan müştərilərin **90%-dən çoxu** vaxtında müəyyən edilir.
- **Hədəfli təkliflər:** SHAP hər müştərinin əsas risk səbəblərini göstərir (məsələn, aktivliyin düşməsi və ya dəstəyə tez-tez zənglər). Bu da hamıya eyni endirimi göndərmək əvəzinə uyğun təklif seçməyə kömək edir.
- **Rahat istifadə:** Streamlit paneli sayəsində texniki bilik tələb olunmadan müştəri risklərini yoxlamaq və fərqli ROI ssenarilərini sınaqdan keçirmək mümkündür.

## Layihənin Strukturu

```text
.
├── data/
│   ├── raw/                  # İlkin BankChurners.csv (git tərəfindən izlənilmir)
│   └── processed/            # Təmizlənmiş məlumatlar (git tərəfindən izlənilmir)
├── models/                   # Saxlanılmış model və metrikalar (git-də yoxdur)
├── notebooks/
│   └── 01_eda.ipynb          # Məlumatların kəşfiyyat təhlili (EDA)
├── reports/
│   └── figures/              # ROI və SHAP qrafikləri
├── src/
│   ├── __init__.py
│   ├── preprocessing.py      # Sızmanın silinməsi və yeni əlamətlərin yaradılması
│   ├── train.py              # Kross-validasiya və modellərin müqayisəsi
│   └── evaluate.py           # Hədd seçimi və SHAP qrafikləri
├── app.py                    # İnteraktiv Streamlit paneli
├── requirements.txt          # Tətbiq və təlim kitabxanaları
├── requirements-dev.txt      # EDA notebook-u üçün əlavə paketlər
├── .gitignore
├── LICENSE
├── README.md                 # İngiliscə sənədləşmə
├── README.ru.md              # Rusca sənədləşmə
└── README.az.md              # Azərbaycanca sənədləşmə
```

## Necə İşə Salmalı

1. Virtual mühit yaradıb aktivləşdirin (Python 3.12) və lazımi kitabxanaları quraşdırın:
   ```bash
   python -m venv .venv
   # Windows (PowerShell):
   .\.venv\Scripts\Activate.ps1
   # Linux / macOS:
   # source .venv/bin/activate

   pip install -r requirements.txt
   ```
2. **Sürətli demo (Kaggle-dən məlumat yükləmədən):** birbaşa Streamlit panelini işə salın. Əgər `models/` qovluğunda lokal fayllar yoxdursa, tətbiq GitHub Release `v1.0.0`-dan hazır demo fayllarını SHA-256 yoxlaması ilə avtomatik yükləyəcək:
   ```bash
   streamlit run app.py
   ```
3. **Layihəni sıfırdan işlətmək üçün:** `BankChurners.csv` faylını `data/raw/BankChurners.csv` yoluna yerləşdirin və ardıcıl işə salın:
   ```bash
   python -m src.preprocessing
   python -m src.train
   python -m src.evaluate --offer-cost 50 --churn-loss 500 --save-rate 0.30
   ```
4. İstəsəniz notebook paketlərini quraşdırıb EDA-nı açın:
   ```bash
   pip install -r requirements-dev.txt
   jupyter lab notebooks/01_eda.ipynb
   ```
