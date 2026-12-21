# תרגילי הקורס, שנה ג'

כל תרגיל בתיקייה משלו: `t1`, `t2`, ... לכל תרגיל יש README משלו עם הוראות התקנה והרצה.

| תרגיל | פרויקט | תיאור |
|---|---|---|
| t1 | [study-planner](t1/study-planner/) | סוכן אחד, שני harnesses: מתכנן לימודים על ה-API הגולמי ועל Claude Agent SDK, עם תרחיש, מדידה ו[דוח השוואה](t1/study-planner/REPORT.md) |
| t2 | [lesson-02-car-rag](t2/lesson-02-car-rag/) | שיפור אחזור ב-RAG לחברת רכב דמיונית, שלב אחרי שלב: חיתוך לפי כותרות, חיפוש היברידי (RRF), סינון לפי מטא־דאטה ואימות ציטוטים, עם מדידה אחרי כל שלב ו[דוח](t2/lesson-02-car-rag/REPORT.md) |
| t3 | [lesson-03-agent-observability](t3/lesson-03-agent-observability/) | ניטור סוכן השירות של אופק רכב: traces ו־sessions ב־Langfuse, מסד שיחות ב־SQLite ו־Pipeline שמפיק דוח, עם [דוח](t3/lesson-03-agent-observability/REPORT.md) |
| t4 | [lesson-04-research-evals](https://github.com/chasipovarsky/lesson-04-research-evals) | הערכת סוכן מחקר ושער CI (ריפו נפרד) |
| t5 | [lesson-05-token-economics](t5/) | הורדת העלות של סוכן המחקר של אופק רכב בלי לפגוע באיכות: prompt caching (כולל תיקון ה־prefix ששבר את ה־cache) ו־model routing בין Haiku ל־Sonnet, עם מדידה של עלות, p50/p95 ואיכות אחרי כל שלב ([הערות עבודה](t5/notes.md)). PRs לשער ב־lesson-04: [מעבר ל־routed (עובר)](https://github.com/chasipovarsky/lesson-04-research-evals/pull/3), [מעבר ל־haiku (נחסם על איכות)](https://github.com/chasipovarsky/lesson-04-research-evals/pull/4) |

הסביבה הווירטואלית של כל תרגיל (`t1/.venv` וכו') לא נשמרת ב-git. מתקינים אותה מחדש לפי ה-README של התרגיל.
