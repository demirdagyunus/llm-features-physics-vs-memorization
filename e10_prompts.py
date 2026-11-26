"""Phase 4 · E10: Turkish versions of the L1-L4 prompts (prereg A17).

Run from ml-lab-009:   python3 e10_prompts.py

Same identifiers, JSON keys and example rows as the English confirmatory prompts
(prompts/build.py); only the natural-language text is Turkish.
Outputs: prompts/rendered_e10/<cond>tr_g<seed>.json, prompts/manifest_e10.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "prompts"))
import build as b1  # noqa: E402

OUT = HERE / "prompts" / "rendered_e10"
MANIFEST = HERE / "prompts" / "manifest_e10.json"

RULES_TR = """Kurallar:
- Yalnızca şu işlemleri kullan: + - * / ( ) log Abs sqrt Min Max, < ve > karşılaştırmaları ve **2 ya da **3 biçiminde yazılmış üsler
- Yalnızca yukarıdaki sütun adlarını ve sayıları kullan
- Her formül bir seferde tek bir satır için, o satırdaki değerlerden hesaplanır. Bir sütunun tamamına ait istatistik kullanma (ortalama ya da toplam yok, tek bir sütunun Min'i ya da Max'ı yok); Min ve Max iki ya da daha fazla değeri karşılaştırmalı, ör. Max(a, b)
- (a > b) gibi bir karşılaştırma doğruysa 1, yanlışsa 0 verir; koşulları çarparak birleştir, ör. (a > 5) * (b < 3). if/else, and, or, ==, & ya da ?: yazma
- Karekök için sqrt(...) kullan; **0.5 gibi başka üsler yazma
- Yanıtın YALNIZCA bir JSON dizisi olsun, başka metin yazma:
  [{"name": "...", "formula": "...", "reason": "tek cümle"}]"""

COLS_MILL = """Sütunlar:
  type_ord        ürün kalite tipi (1 = düşük, 2 = orta, 3 = yüksek)
  air_temp_K      ortam hava sıcaklığı [K]
  process_temp_K  proses sıcaklığı [K]
  rpm             iş mili dönüş hızı [dev/dk]
  torque_Nm       iş mili torku [Nm]
  tool_wear_min   kesici takımın toplam kullanım süresi [dk]"""

COLS_GREEN = """Sütunlar:
  type_ord        sera sınıfı (1, 2, 3)
  air_temp_K      dış hava sıcaklığı [K]
  process_temp_K  sera içi sıcaklık [K]
  rpm             havalandırma fanı devri [dev/dk]
  torque_Nm       fan motoru torku [Nm]
  tool_wear_min   hava filtresinin yaşı [dk]"""

MILL = ("Bir CNC freze tezgâhının işlem kayıtlarından, tezgâhın bir sonraki işlemde arızalanıp arızalanmayacağını "
        "tahmin eden bir model kuruyoruz. Etiketli veri çok az.")
TASK_MILL = "Görev: Bu sütunlardan türetilen, arızaları normal işlemlerden ayırmaya yardım edecek EN FAZLA 8 yeni özellik öner."

TEMPLATES = {
    "L1": ("Deneyimli bir imalat ve bakım mühendisi ve veri bilimcisisin.",
           f"{MILL}\n\n{COLS_MILL}\n\n{TASK_MILL}\n\n{RULES_TR}"),
    "L2": ("Deneyimli bir imalat ve bakım mühendisi ve veri bilimcisisin.",
           f"{MILL}\n\n{COLS_MILL}\n\nEğitim verisinden 10 satır (failure = 1 tezgâhın arızalandığı anlamına gelir):\n{{ROWS}}\n\n"
           f"{TASK_MILL}\n\n{RULES_TR}"),
    "L3": ("Bir veri bilimcisisin.",
           "İkili sınıflandırma problemi. Sütunlar: x1, x2, x3, x4, x5, x6. Hedef: y (0/1). Etiketli veri çok az.\n\n"
           "Eğitim verisinden 10 satır:\n{ROWS}\n\n"
           "Görev: Bu sütunlardan türetilen, y = 1'i y = 0'dan ayırmaya yardım edecek EN FAZLA 8 yeni özellik öner.\n\n" + RULES_TR),
    "L4": ("Deneyimli bir iklimlendirme mühendisi ve veri bilimcisisin.",
           "Bir sera iklimlendirme sisteminin kayıtlarından, sistemin bir sonraki döngüde arızalanıp arızalanmayacağını "
           f"tahmin eden bir model kuruyoruz. Etiketli veri çok az.\n\n{COLS_GREEN}\n\n"
           "Görev: Bu sütunlardan türetilen, arızaları normal döngülerden ayırmaya yardım edecek EN FAZLA 8 yeni özellik öner.\n\n"
           + RULES_TR),
}


def main() -> None:
    frame = b1.load_frame()
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {"rendered": {}}
    for cond, (system, user) in TEMPLATES.items():
        for g in b1.GEN_SEEDS:
            en = json.loads((b1.RENDERED / f"{cond}_g{g}.json").read_text("utf-8"))
            rows = en["row_indices"]
            text = user.replace("{ROWS}", b1.format_rows(frame, rows, anonymous=cond == "L3")) if rows else user
            full = system + "\n" + text
            leaked = [v for v, hit in b1.count_thresholds(full).items() if hit]
            if leaked or b1.IDENTIFY.search(full):
                raise AssertionError(f"{cond} g{g}: leak {leaked}")
            # the English word list matches the Turkish word "Görev" (task) via "rev"; it is removed before the check
            if cond == "L3" and b1.FORBIDDEN_L3.search(full.replace("Görev", "")):
                raise AssertionError(f"L3tr: domain word {b1.FORBIDDEN_L3.search(full.replace('Görev', '')).group(0)!r}")
            key = f"{cond}tr_g{g}"
            rec = {"condition": f"{cond}tr", "gen_seed": g, "system": system, "user": text, "row_indices": rows,
                   "column_map": en["column_map"], "sha256": b1.sha(system + "\n\n" + text)}
            (OUT / f"{key}.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False), encoding="utf-8")
            manifest["rendered"][key] = rec["sha256"]
    MANIFEST.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(len(manifest["rendered"]), "prompts; manifest sha256", b1.sha(MANIFEST.read_text("utf-8")))
    print(json.loads((OUT / "L2tr_g101.json").read_text("utf-8"))["user"][:900])


if __name__ == "__main__":
    main()
