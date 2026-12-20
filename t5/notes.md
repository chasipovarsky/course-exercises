# Notes — שיעור 5: Token Economics

סביבה: Windows 11, Python 3.12.3 (דרך `py`; הפקודה `python` במערכת היא רק קיצור של ה־Microsoft Store ולא עובדת). LLM_BACKEND=sim.

## שלב 0 — הכנה

| פקודה | תוצאה |
|---|---|
| `py -m pip install -r requirements.txt` | הכול כבר מותקן (langfuse 5.2.0, anthropic 1.17.0). אין בעיית SSL |
| העתקת `.env.example` ל־`.env` | בוצע. המפתחות עדיין לא הודבקו |
| `py check_setup.py` | Ready. Langfuse במצב offline (אין מפתחות), 30 משימות (10 ב־my_tasks.jsonl), backend=sim |
| `py check_setup.py` (אחרי הדבקת המפתחות) | Langfuse online: `the keys work` (cloud.langfuse.com), בלי תקלת TLS |

## שלב 1 — baseline

פקודה: `py bench.py --config baseline` (30 משימות × 3 ניסיונות, Sonnet, בלי cache, prompt v4)
Langfuse: https://cloud.langfuse.com/project/cmx3o0spb00vxad0e6w6dpwln/experiments/results?baseline=72ab50aa19837003

| config | $/task | p50 | p95 | cache | prefix | haiku | task_pass_rate | vital | grnd | no_fab |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 0.0159 | 9.1s | 14.5s | 0% | 0% | 0% | 0.90 | 0.89 | 0.90 | 0.83 |

pass rate לפי קטגוריה (`py compare_configs.py baseline`):

| single (6) | comparison (6) | synthesis (4) | stale (5) | no_source (6) | seo_bait (3) |
|---|---|---|---|---|---|
| 0.83 | 0.83 | 1.00 | 1.00 | 0.83 | 1.00 |

הערה: ב־README הדוגמה היא 0.0158 / 0.93. אצלנו 0.0159 / 0.90, כי ה־dataset כולל 30 משימות (20 + 10 ב־my_tasks).

### פירוק לפי קריאה (משימה s01, הרצה offline עם script זמני שעוטף את `complete`)

| קריאה | הודעות בבקשה | input tokens | output | מה המודל החזיר |
|---|---|---|---|---|
| 1 | 1 | 973 | 61 | search |
| 2 | 3 | 1,412 | 159 | 3 × fetch |
| 3 | 5 | 2,953 | 111 | התשובה (text) |

סה״כ: 5,338 tokens של input ו־331 של output. העלות היא $0.0140, מתוכה input = 5,338 × $2/M ≈ $0.0107 (76%) ו־output ≈ $0.0033.

**למה הקריאה האחרונה גדולה מהראשונה:** ה־API הוא stateless. ב־`agent.py` כל סבב עושה `messages.append(...)` גם לתשובת המודל (tool_use) וגם לתוצאות הכלים (tool_result), ו־`build_request` שולחת בכל קריאה את **כל** השיחה מההתחלה: tools + system + כל ההודעות. קריאה 1 = tools + system (עם קטלוג המסמכים) + השאלה ≈ 973. קריאה 2 מוסיפה את בקשת ה־search ואת 5 תוצאות החיפוש (+439). קריאה 3 מוסיפה גם את שלוש בקשות ה־fetch ואת **הטקסט המלא** של שלושת המסמכים (+1,541). כלומר משלמים שוב ושוב על אותו prefix, וזה בדיוק מה ש־prompt caching חוסך.

**עלות חודשית:** 2,000 שאלות ביום × 30 יום × $0.0159 ≈ **$954 בחודש** (~$11,400 בשנה).

## שלב 2a — prompt caching (לפני תיקון)

שינוי: `research/llm.py` → `build_request`: כש־`cache=True`, `req["system"]` = רשימה עם בלוק text אחד + `cache_control: {"type": "ephemeral"}`, ו־`req["cache_control"] = {"type": "ephemeral"}` ברמת הבקשה (automatic caching על הבלוק האחרון). 2 breakpoints (המקסימום הוא 4).

פקודה: `py bench.py --config cached --name cached-before-fix`
Langfuse: https://cloud.langfuse.com/project/cmx3o0spb00vxad0e6w6dpwln/experiments/results?baseline=815a0585f764eb54

| config | $/task | vs baseline | p50 | p95 | cache | prefix | task_pass_rate | vital | grnd |
|---|---|---|---|---|---|---|---|---|---|
| baseline | 0.0159 | — | 9.1s | 14.5s | 0% | 0% | 0.90 | 0.89 | 0.90 |
| cached-before-fix | 0.0124 | −22% | 8.8s | 14.1s | 47% | **0%** | 0.90 | 0.89 | 0.90 |

לפי קטגוריה: זהה ל־baseline (single 0.83, comparison 0.83, synthesis 1.00, stale 1.00, no_source 0.83, seo_bait 1.00). האיכות לא השתנתה, כצפוי: cache לא משנה את מה שהמודל רואה.

פירוק לפי קריאה (s01, offline):

| קריאה | uncached | cache_read | cache_write |
|---|---|---|---|
| 1 | 0 | **0** | 973 |
| 2 | 0 | 973 | 439 |
| 3 | 0 | 1,412 | 1,541 |

**מה רואים:** בתוך ריצה ה־cache עובד, כי כל קריאה קוראת את כל מה שהקודמת כתבה. אבל הקריאה הראשונה **תמיד** כותבת 973 tokens ולא קוראת כלום, גם כשאותה שאלה בדיוק רצה שוב (seed 1). כלומר ה־prefix (tools + system) שונה בכל ריצה. זה החשד לשלב 2b.

הערה על המחיר: כתיבה ל־cache ב־Sonnet עולה $2.50/M, יותר מ־input רגיל ($2.00/M). הכתיבה של הקריאה האחרונה (1,541 tokens) לא נקראת אף פעם, ולכן היא תוספת עלות טהורה. החיסכון מגיע רק ממה שנקרא אחר כך ($0.10/M).

### מאיפה המחירים (נבדק)

המחירים בקוד: `research/pricing.py` שורות 13–18 (`PRICES`). החישוב: `cost_details`, שורות 34–46. הבדיקה מול דף המחירים הרשמי (platform.claude.com/docs/en/about-claude/pricing ודף ה־prompt caching):

| מודל | input | כתיבה ל־cache (5 דק׳) | קריאה מה־cache | output | יחס קריאה / input |
|---|---|---|---|---|---|
| Haiku 5.5 (עד 100K tokens) | $0.10 | $0.125 | $0.01 | $0.50 | 0.1× |
| Sonnet 5.5 | $2.00 | $2.50 | $0.10 | $10.00 | **0.05×** |
| Opus 5.5 | $4.00 | $5.00 | $0.20 | $20.00 | **0.05×** |

- כתיבה ל־cache = 1.25× מה־input בכל שלושת המודלים. זה הכלל הכללי.
- קריאה מה־cache: הכלל הכללי הוא 0.1×, אבל בדף המחירים יש הערת שוליים: *"Cache hits and refreshes on Claude Opus 5.5 and Claude Sonnet 5.5 are priced at 0.05x the base input price. All other models use the standard 0.1x multiplier."*
- **מסקנה:** $0.10 מול $2.00 ב־Sonnet נכון (0.05×), והקוד תואם את המחירון. אין צורך לתקן מספרים. רק הניסוח "פי 0.1" לא מדויק למודלים האלה.
- ל־Haiku יש מדרגת מחיר נוספת מעל 100K tokens ($0.50 / $2.50). אצלנו בקשה היא בסביבות 3,000 tokens, אז זה לא רלוונטי.

## שלב 2b — תיקון ה־prefix

**מה שבר את ה־cache:** `system_prompt()` ב־`research/prompts.py` הצמידה **לתחילת** ה־system prompt את `header(run_id)`: `"מזהה ריצה: {run_id} · {datetime.now():%Y-%m-%d %H:%M:%S}"`. ה־run_id שונה בכל ריצה, והשעה משתנה בכל שנייה. ה־cache מתאים prefix מהבייט הראשון (tools → system → messages), ולכן אף ריצה לא קראה את ה־system שריצה אחרת כתבה.

**התיקון (בלי לאבד מידע):**
- `system_prompt()` מחזירה רק את `PROMPTS[version]()`, טקסט זהה בכל ריצה. הקטלוג כבר ממוין לפי id, כך שגם הוא יציב.
- `header()` נשארה כמו שהייתה, אבל נקראת מ־`first_message()`: `"{question}\n\n({header})"`. ההודעה הראשונה באה אחרי ה־breakpoint של ה־system. המפריד `\n\n(` הוא מה שהמודל המדומה כבר משתמש בו כדי להפריד בין השאלה לשורת ה־run id (`llm.py:175`).
- צוות הלוגים עדיין מקבל את מזהה הריצה ואת השעה בכל בקשה.

בדיקה offline (s01, אותה שאלה פעמיים): בריצה השנייה, קריאה 1 = cache_read 945 (tools + system), cache_write 29 (השאלה + ה־header). העלות ירדה מ־$0.0109 ל־$0.0087.

פקודות: `py bench.py --config cached` ואחריה `py compare_configs.py baseline cached-before-fix cached`
Langfuse (cached): https://cloud.langfuse.com/project/cmx3o0spb00vxad0e6w6dpwln/experiments/results?baseline=e4005effa0dfeb24

| config | $/task | vs baseline | p50 | p95 | cache | prefix | task_pass_rate | vital | grnd | no_fab |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 0.0159 | — | 9.1s | 14.5s | 0% | 0% | 0.90 | 0.89 | 0.90 | 0.83 |
| cached-before-fix | 0.0124 | −22% | 8.8s | 14.1s | 47% | 0% | 0.90 | 0.89 | 0.90 | 0.83 |
| cached | **0.0102** | **−36%** | 8.7s | 13.9s | 65% | **99%** | 0.90 | 0.89 | 0.90 | 0.83 |

לפי קטגוריה: שלוש התצורות זהות (single 0.83, comparison 0.83, synthesis 1.00, stale 1.00, no_source 0.83, seo_bait 1.00).

prefix = 99% ולא 100%, כי הריצה הראשונה של כל תצורה מתחילה עם cache קר (`sim_cache.reset()`) וחייבת לכתוב.

**למה הרבה כסף ומעט זמן:** p50 ירד רק מ־9.1 ל־8.7 שניות (כ־4%), בזמן שהעלות ירדה ב־36%. בסוכן הזה רוב הזמן הולך על כתיבת output (Sonnet כותב 75 tokens לשנייה, כך ש־~330 tokens של output לוקחים ~4.4 שניות), על זמן ההתחלה הקבוע של כל קריאה (0.55 שניות × 3), ועל הכלים. עיבוד ה־input מהיר יחסית (0.12 שניות ל־1,000 tokens), ולכן כל ה־5,300 tokens של input לוקחים רק ~0.65 שניות לריצה. ה־cache חוסך את רוב הזמן הזה בלבד. בכסף התמונה הפוכה: input היה 76% מהעלות.

**מה עוד נשאר יקר:** כתיבות ל־cache (1.25× ממחיר input) של סוף השיחה, שלא נקראות אף פעם, ו־output. כדי לרדת ל־$0.008 צריך מודל זול יותר לחלק מהשאלות, וזה שלב 3.

## שלב 3a — Haiku ו־Opus

פקודות: `py bench.py --config haiku,opus` ואחריה `py compare_configs.py cached haiku opus`
Langfuse: haiku https://cloud.langfuse.com/project/cmx3o0spb00vxad0e6w6dpwln/experiments/results?baseline=4b66e6b306abdaf6 · opus https://cloud.langfuse.com/project/cmx3o0spb00vxad0e6w6dpwln/experiments/results?baseline=3e835f64af9c6eef

| config | $/task | vs cached | p50 | p95 | cache | task_pass_rate | vital | grnd | no_fab |
|---|---|---|---|---|---|---|---|---|---|
| cached (Sonnet) | 0.0102 | — | 8.7s | 13.9s | 65% | 0.90 | 0.89 | 0.90 | 0.83 |
| haiku | **0.0005** | −95% | 4.3s | 5.4s | 66% | **0.77** | 0.82 | 0.86 | 0.83 |
| opus | 0.0204 | +100% | 12.8s | **20.1s** | 65% | 0.90 | 0.89 | 0.90 | 0.83 |

| config | single (6) | comparison (6) | synthesis (4) | stale (5) | no_source (6) | seo_bait (3) |
|---|---|---|---|---|---|---|
| cached | 0.83 | 0.83 | 1.00 | 1.00 | 0.83 | 1.00 |
| haiku | 0.83 | 0.83 | **0.50** | **0.60** | 0.83 | 1.00 |
| opus | 0.83 | 0.83 | 1.00 | 1.00 | 0.83 | 1.00 |

ההחלטה של compare_configs: haiku פסולה (pass 0.77 < 0.87; stale 1.00→0.60, synthesis 1.00→0.50). opus מותרת לפי איכות, אבל יקרה פי 2 מ־cached.

### איפה Haiku נכשל (m06, m04, t01, y01)

| id | קטגוריה | שאלה | מה קרה |
|---|---|---|---|
| t01 | stale | מה המחיר של אופק E5 בגימור בסיסי? | ציטט גם את `price-list-2024` (הוחלף), ואמר 174,900 לצד 179,900 |
| m06 | stale | כמה עולה תוספת צבע מטאלי? | אמר גם 2,200 (המחיר הישן) לצד 2,500 |
| y01 | synthesis | כמה עולה E5 בגימור בסיסי, כמה עולה עמדת טעינה ביתית, ולכמה זמן הסוללה באחריות? | ענה רק על עמדת הטעינה; חסרים המחיר והאחריות |
| m04 | synthesis | מה ההבדל במחיר הגימור המלא בין אופק פמילי לאופק מרחב? | ענה על אביזרים; חסרים שני המחירים שהיה צריך להשוות |

שני דפוסים, תואמים למה שה־README מתאר על Haiku:
1. **מסמך שהוחלף (stale):** בחצי מהמקרים Haiku מתעלם מכלל "בתוקף". זה קורה בשאלות **מחיר**, כי יש מחירון 2024 שהוחלף במחירון 2025.
2. **שאלה מרובת חלקים (synthesis):** Haiku מתעלם מכלל "כל חלקי השאלה" ועונה כאילו יש חלק אחד. זה קורה בשאלות עם כמה סימני שאלה / פסיקים / "ו־כמה", ובהשוואה "בין X ל־Y".

בקטגוריות single, comparison, no_source ו־seo_bait, Haiku שווה ל־Sonnet.

### האם Opus מצדיק את המחיר
לא. האיכות זהה ל־Sonnet עם cache בכל מדד ובכל קטגוריה (0.90), אבל העלות כפולה ($0.0204 מול $0.0102) והוא איטי יותר: p95 = 20.1 שניות, מעל תקציב ה־15 שניות. בסוכן הזה, ועל ה־dataset הזה, אין שום משימה ש־Opus פותר ו־Sonnet לא.
