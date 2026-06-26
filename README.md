# Αξιολόγηση LLMs στην Παραγωγή Διαγραμμάτων Κλάσεων UML (Text-to-UML)

Πειραματικός κώδικας της πτυχιακής εργασίας **«Χρήση LLMs στην Ανάλυση Συστήματος»**.
Πρόκειται για μια μελέτη αναπαραγωγής (replication study) που αξιολογεί τέσσερα
σύγχρονα Μεγάλα Γλωσσικά Μοντέλα (LLMs) στην παραγωγή διαγραμμάτων κλάσεων UML
(σε PlantUML) από κειμενικές απαιτήσεις, συγκρίνοντας τις στρατηγικές προτροπής
**Zero-shot** και **Chain-of-Thought (CoT)**.

Τα μοντέλα που αξιολογούνται: **GPT-5.5**, **Claude Sonnet 4.6**,
**Gemini 3.5 Flash** και **DeepSeek-V4-flash**. Το πείραμα παράγει 160 εκτελέσεις
(20 ασκήσεις × 4 μοντέλα × 2 στρατηγικές).

---

## Αρχιτεκτονική

Το πείραμα είναι οργανωμένο σε έναν αγωγό (pipeline) πέντε φάσεων. Κάθε φάση
είναι ένα αυτόνομο script που επικοινωνεί με τις υπόλοιπες μέσω αρχείων στον
δίσκο. Η παραγωγή των διαγραμμάτων (Φάση 2) είναι **αυστηρά απομονωμένη** από την
αξιολόγησή τους (Φάσεις 4–5), ώστε να αποκλειστεί κάθε διαρροή πληροφορίας.

| Φάση | Script               | Λειτουργία                                                    |
| ---- | -------------------- | ------------------------------------------------------------- |
| 2    | `phase2_generate.py` | Παραγωγή κώδικα PlantUML από τα LLMs                          |
| 3    | `phase3_validate.py` | Εξαγωγή κώδικα & έλεγχος συντακτικής ορθότητας (μεταγλώττιση) |
| 4    | `phase4_compare.py`  | Σημασιολογική σύγκριση με τις λύσεις αναφοράς (gold standard) |
| 5    | `phase5_stats.py`    | Στατιστική ανάλυση & παραγωγή γραφημάτων                      |

**Βοηθητικά module:**

- `uml_parser.py` — Συντακτικός αναλυτής PlantUML· εξάγει δομημένα στοιχεία
  (κλάσεις, ιδιότητες, μέθοδοι με τύπους/ορατότητα/παραμέτρους, συσχετίσεις).
- `matching.py` — Λογική αντιστοίχισης (cascading matching) και υπολογισμού
  της Σημασιολογικής Απόστασης.

---

## Προαπαιτούμενα

- **Python 3.10+**
- **Java (JDK 11+)** — μόνο αν χρησιμοποιηθεί τοπική μεταγλώττιση μέσω
  `plantuml.jar` στη Φάση 3.
- Κλειδιά API για τα τέσσερα μοντέλα (βλ. «Ρύθμιση κλειδιών» παρακάτω).

---

## Εγκατάσταση

```bash
# 1. Κλωνοποίηση του repository
git clone <repository-url>
cd <repository-folder>

# 2. (Προτείνεται) Δημιουργία εικονικού περιβάλλοντος
python -m venv venv
source venv/bin/activate        # Linux / macOS
venv\Scripts\activate           # Windows

# 3. Εγκατάσταση εξαρτήσεων
pip install -r requirements.txt
```

> **Σημείωση:** Οι βιβλιοθήκες `rapidfuzz` (λεξιλογική ομοιότητα) και
> `sentence-transformers` (σημασιολογικά embeddings) φορτώνονται προαιρετικά·
> αν λείπουν, ο κώδικας πέφτει σε εναλλακτική υλοποίηση (`difflib`) ή
> απενεργοποιεί το αντίστοιχο επίπεδο αντιστοίχισης.

---

## Ρύθμιση κλειδιών API

Τα κλειδιά διαβάζονται από μεταβλητές περιβάλλοντος. Δημιουργήστε ένα αρχείο
`.env` στη ρίζα του project (φορτώνεται αυτόματα μέσω `python-dotenv`):

```
OPENAI_API_KEY=sk-...
ANTHROPIC_API_KEY=sk-ant-...
GOOGLE_API_KEY=...
DEEPSEEK_API_KEY=...
```

---

## Εκτέλεση του πειράματος

### Φάση 2 — Παραγωγή (Generation)

Εκτελείται μία φορά ανά συνδυασμό μοντέλου & στρατηγικής (8 εκτελέσεις συνολικά).
Τα αποτελέσματα γράφονται στον φάκελο `runs/` (ένα `.jsonl` ανά συνδυασμό).

```bash
python phase2_generate.py --provider openai    --model gpt-5.5            --strategy zero-shot
python phase2_generate.py --provider openai    --model gpt-5.5            --strategy cot
python phase2_generate.py --provider anthropic --model claude-sonnet-4-6  --strategy zero-shot
python phase2_generate.py --provider anthropic --model claude-sonnet-4-6  --strategy cot
python phase2_generate.py --provider google    --model gemini-3.5-flash   --strategy zero-shot
python phase2_generate.py --provider google    --model gemini-3.5-flash   --strategy cot
python phase2_generate.py --provider deepseek  --model deepseek-v4-flash  --strategy zero-shot
python phase2_generate.py --provider deepseek  --model deepseek-v4-flash  --strategy cot
```

**Ορίσματα:**

| Όρισμα       | Περιγραφή                                          | Προεπιλογή      |
| ------------ | -------------------------------------------------- | --------------- |
| `--provider` | `openai` \| `anthropic` \| `google` \| `deepseek`  | _(υποχρεωτικό)_ |
| `--model`    | Το αναγνωριστικό (string) του μοντέλου του παρόχου | _(υποχρεωτικό)_ |
| `--strategy` | `zero-shot` \| `cot`                               | _(υποχρεωτικό)_ |
| `--dataset`  | Διαδρομή στο σύνολο δεδομένων                      | `dataset.json`  |
| `--outdir`   | Φάκελος εξόδου                                     | `runs`          |
| `--sleep`    | Παύση (δευτ.) μεταξύ κλήσεων API                   | `1.5`           |

> Το script είναι **resumable**: γράφει append-only και προσπερνά τις
> ασκήσεις που έχουν ήδη ολοκληρωθεί. Σε διακοπή, απλώς εκτελέστε το ξανά.
> Η θερμοκρασία (temperature) ορίζεται σε `0.0`· για μοντέλα που δεν την
> υποστηρίζουν, καταγράφεται η πραγματική τιμή που χρησιμοποιήθηκε.

### Φάση 3 — Εξαγωγή & Συντακτικός Έλεγχος

Διαβάζει τα `runs/`, εξάγει τον κώδικα PlantUML και ελέγχει τη μεταγλώττιση.
Παράγει το `compiled.jsonl`.

```bash
# Επιλογή A: απομακρυσμένη μεταγλώττιση (plantweb, δεν χρειάζεται Java)
python phase3_validate.py --runs runs --out compiled.jsonl --backend plantweb

# Επιλογή B: τοπική μεταγλώττιση (απαιτεί plantuml.jar & Java)
python phase3_validate.py --runs runs --out compiled.jsonl \
    --backend jar --plantuml-jar path/to/plantuml.jar --java path/to/java
```

**Ορίσματα:**

| Όρισμα             | Περιγραφή                                         | Προεπιλογή             |
| ------------------ | ------------------------------------------------- | ---------------------- |
| `--runs`           | Φάκελος με τα αρχεία της Φάσης 2                  | `runs`                 |
| `--out`            | Αρχείο εξόδου                                     | `compiled.jsonl`       |
| `--backend`        | `jar` (τοπικό) \| `plantweb` (απομακρυσμένο)      | `jar`                  |
| `--plantuml-jar`   | Διαδρομή στο `plantuml.jar` (για `--backend jar`) | —                      |
| `--java`           | Διαδρομή στο εκτελέσιμο Java                      | `java` (ή `$JAVA_EXE`) |
| `--preflight-only` | Μόνο offline δομικός έλεγχος, χωρίς μεταγλώττιση  | —                      |
| `--no-compile`     | Παράλειψη της μεταγλώττισης                       | —                      |

> **Σημείωση για το `--backend plantweb`:** Σε αμφίσημες απαντήσεις του
> διακομιστή (HTTP 400), συνιστάται επαλήθευση των συγκεκριμένων περιπτώσεων
> με τοπικό `plantuml.jar`, ώστε να μην προσμετρηθεί ως συντακτικό σφάλμα μια
> αποτυχία του διακομιστή.

### Φάση 4 — Σημασιολογική Σύγκριση

Συγκρίνει τα έγκυρα διαγράμματα με τις λύσεις αναφοράς. Παράγει το `metrics.csv`
(και προαιρετικά το `alignments.jsonl` με τις αντιστοιχίσεις).

```bash
python phase4_compare.py --compiled compiled.jsonl --dataset dataset.json \
    --out metrics.csv --embeddings on
```

**Ορίσματα:**

| Όρισμα             | Περιγραφή                                  | Προεπιλογή         |
| ------------------ | ------------------------------------------ | ------------------ |
| `--compiled`       | Έξοδος της Φάσης 3                         | `compiled.jsonl`   |
| `--dataset`        | Σύνολο δεδομένων με τις λύσεις αναφοράς    | `dataset.json`     |
| `--out`            | Αρχείο μετρικών εξόδου                     | `metrics.csv`      |
| `--embeddings`     | `on` (σημασιολογική αντιστοίχιση) \| `off` | `on`               |
| `--alignments-out` | Αρχείο καταγραφής αντιστοιχίσεων           | `alignments.jsonl` |

> Με `--embeddings on`, την πρώτη φορά κατεβαίνει το μοντέλο
> `all-MiniLM-L6-v2` (~80 MB) και αποθηκεύεται τοπικά στην cache. Δεν
> απαιτείται κλειδί ή σύνδεση μετά το πρώτο κατέβασμα.

### Φάση 5 — Στατιστική Ανάλυση

Διαβάζει το `metrics.csv` και παράγει συγκεντρωτικούς πίνακες, ελέγχους
σημαντικότητας και γραφήματα στον φάκελο `stats/`.

```bash
python phase5_stats.py --metrics metrics.csv --outdir stats
```

**Ορίσματα:**

| Όρισμα         | Περιγραφή                      | Προεπιλογή    |
| -------------- | ------------------------------ | ------------- |
| `--metrics`    | Έξοδος της Φάσης 4             | `metrics.csv` |
| `--outdir`     | Φάκελος εξόδου                 | `stats`       |
| `--no-figures` | Παράλειψη παραγωγής γραφημάτων | —             |

---

## Σύνολο δεδομένων (Dataset)

Το `dataset.json` περιέχει τις 20 ασκήσεις (κείμενο απαιτήσεων, επίπεδο
δυσκολίας) μαζί με τις δομημένες λύσεις αναφοράς (gold standard). Οι λύσεις
αναφοράς μεταγράφηκαν από τα οπτικά διαγράμματα της αρχικής μελέτης σε δομημένη
μορφή (κλάσεις, ιδιότητες, μέθοδοι, τύποι, δείκτες ορατότητας, συσχετίσεις).

---

## Πλήρης ροή με μία ματιά

```bash
# 1. Παραγωγή (×8 συνδυασμοί — βλ. Φάση 2)
python phase2_generate.py --provider <p> --model <m> --strategy <s>   # ...

# 2. Συντακτικός έλεγχος
python phase3_validate.py --runs runs --out compiled.jsonl --backend plantweb

# 3. Σημασιολογική σύγκριση
python phase4_compare.py --compiled compiled.jsonl --dataset dataset.json \
    --out metrics.csv --embeddings on

# 4. Στατιστική ανάλυση
python phase5_stats.py --metrics metrics.csv --outdir stats
```

---

## Δομή αρχείων εξόδου

```
runs/                     # Φάση 2: ακατέργαστες απαντήσεις των μοντέλων (.jsonl)
compiled.jsonl            # Φάση 3: κώδικας + αποτέλεσμα μεταγλώττισης
metrics.csv              # Φάση 4: όλες οι μετρικές ανά εκτέλεση
alignments.jsonl         # Φάση 4: αναλυτικές αντιστοιχίσεις (debug/audit)
stats/                    # Φάση 5: συγκεντρωτικοί πίνακες & γραφήματα
├── summary_by_model.csv
├── summary_by_strategy.csv
├── summary_by_model_strategy.csv
├── summary_by_difficulty.csv
├── significance_tests.csv
└── *.png
```

---

## Αναπαραγωγιμότητα

- Θερμοκρασία `0.0` (greedy decoding) όπου υποστηρίζεται· η πραγματική τιμή
  καταγράφεται ανά εκτέλεση.
- Απομονωμένες συνεδρίες ανά άσκηση (καμία μνήμη πλαισίου μεταξύ ασκήσεων).
- Κατώφλια αντιστοίχισης: λεξιλογικό 0.85, σημασιολογικό 0.80
  (`all-MiniLM-L6-v2`).
- Λόγω της εγγενούς στοχαστικότητας των LLMs, ενδέχεται να υπάρξουν μικρές
  αποκλίσεις στις απαντήσεις μεταξύ εκτελέσεων.
