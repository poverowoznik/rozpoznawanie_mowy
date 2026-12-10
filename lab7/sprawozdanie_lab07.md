# Sprawozdanie laboratoryjne

**Przedmiot:** Uczenie głębokie w systemach rozpoznawania i przetwarzania mowy  
**Zajęcia nr / temat:** 7 - Projekt generacyjny, część 2: budowa i uczenie Char-RNN  
**Autor / grupa:** Jakub Powroźnik, Grupa 5.03  
**Data:** 10.12.2026

**Notatnik:** [lab07.ipynb](lab07.ipynb)  
**Checkpoint do lab 08:** [best.pt](best.pt)

## 1. Cel ćwiczenia

Wytrenowałem model przewidujący następny znak na korpusie przygotowanym na laboratorium 6. Porównałem jednowarstwowe GRU i LSTM przy tych samych danych, oknach i budżecie aktualizacji. Wybrany wariant trenowałem dłużej, zapisałem checkpoint o najniższej stracie walidacyjnej, oceniłem go na odłożonym teście i sprawdziłem generowanie po wczytaniu w świeżej sesji.

## 2. Metoda i implementacja

### 2.1. Korpus, podział i słownik

Użyłem przekazanych plików `train.txt`, `val.txt`, `test.txt` i `slownik.json` z lab 06, bez ponownego dzielenia, czyszczenia ani budowania słownika. Korpus to G. Orwell, „Rok 1984”, tłum. Julia Fiedorczuk, z serwisu Wolne Lektury. Zachowano podział ciągłego tekstu przed tworzeniem okien, w przybliżeniu 80/10/10. Oryginalny słownik ma 94 znaki treningowe i `<unk>` o ID 94, łącznie V=95. W walidacji jeden znak, a w teście dwa znaki są mapowane na `<unk>`.

| Zbiór | Znaki | Okna SEKW=40 | Pozycje w ocenie |
|---|---|---|---|
| Train | 447 326 | 447 286 | - |
| Val | 56 681 | 56 641 | 2 265 640 |
| Test | 55 121 | 55 081 | 2 203 240 |

Wybrałem **SEKW=40**, badaną na lab 06. Jest to kompromis między kontekstem kilku słów a kosztem rekurencji na CPU; porównanie architektur nie zmienia tej długości. Krok okna pozostaje równy 1. Okna powstają osobno w każdym zbiorze, więc żadne nie przekracza granicy podziału. Sumy SHA256 oryginalnych plików zapisano w wynikach i checkpoincie, a kopie dołączone do pracy są identyczne z wejściowymi.

### 2.2. Architektury i konfiguracja

Oba warianty mają układ **Embedding(95, 32) → GRU/LSTM(32, 128; 1 warstwa) → Linear(128, 95)**. Zmieniany jest tylko typ komórki; liczba parametrów wynika z tej zmiany. Modele są jednokierunkowe, `batch_first=True`, dropout=0. Stan ukryty jest zerowany na początku każdego niezależnego okna. Dla każdej pozycji model przewiduje następny znak: wejście `d[i:i+40]`, cel `d[i+1:i+41]`. W treningu wejściami są rzeczywiste znaki z tekstu (teacher forcing).

**Wspólne ustawienia:** batch treningowy 32, Adam, learning rate 0,003, betas=(0,9; 0,999), weight decay=0, gradient clipping normy do 5,0. Ziarno inicjalizacji: 0, ziarno planu danych: 2026. CPU, 4 wątki, obliczenia float32. Środowisko wykonania: Python 3.12.16, PyTorch 2.15.0+cpu, x86_64.

Przed pilotażem wygenerowałem jeden plan pełnych batchy z deterministycznej permutacji indeksów okien treningowych. Każdy model otrzymuje identyczny prefiks tego planu w identycznej kolejności. Trening pobiera tensory okien wektorowo; zgodność z `DatasetZnakowy` jest sprawdzana w notatniku. Wybrany model kontynuuje kolejne batche bez ponownego losowania ani resetu optymalizatora.

### 2.3. Strata i walidacja

Entropię krzyżową liczę na logitach dla wszystkich pozycji: `[B, T, V] → [B*T, V]`, cele `[B*T]`. Średnia strata jest ilorazem sumy strat i liczby ocenionych pozycji, a **PPL=exp(CE)**. W walidacji i teście stosuję `eval()` i `torch.inference_mode()`, bez aktualizacji wag. Ocena obejmuje wszystkie okna; batch ewaluacyjny 256 jest jednakowy dla obu modeli i ma `drop_last=False`. Ostatnie batche mają 65 okien w walidacji i 41 w teście, więc ich wkład jest ważony liczbą celów, nie równą wagą batcha.

## 3. Wyniki

### 3.1. Pomiar czasu i pilotaż

Przed właściwym pilotażem wykonałem dla każdego wariantu 5 kroków rozgrzewki i zmierzyłem kolejne 40 aktualizacji na tych samych batchach. Wagi z tej próby odrzuciłem. Średni czas kroku wyniósł: GRU 0,007414 s, LSTM 0,004226 s. Reguła budżetu ograniczała próbę do 200-600 aktualizacji w setkach, na podstawie 12 s podzielonych przez czas kroku wolniejszego modelu, z dolnym i górnym limitem. Nie obejmowała kosztu walidacji.

Ustalony wspólny limit: **600 aktualizacji**, walidacja po **300 i 600** krokach. Na wariant przypada 768,000 pozycji treningowych. Czasy treningu poniżej obejmują pobieranie batchy, forward, backward i aktualizacje; walidacja jest mierzona oddzielnie.

| Model | Parametry | PPL val / 300 | PPL val / 600 | Trening [s] | Walidacje [s] |
| --- | --- | --- | --- | --- | --- |
| GRU | 77503 | 7,849 | 6,501 | 6,56 | 6,94 |
| LSTM | 98239 | 9,164 | 7,625 | 2,67 | 3,50 |

Wybrałem **GRU**, ponieważ na końcu wspólnego pilotażu miał niższą walidacyjną PPL: 6,501 wobec 7,625 dla LSTM. Kryterium ustaliłem przed uruchomieniem porównania: najmniejsza PPL po tym samym limicie kroków. LSTM był szybszy w pilotażu, ale GRU ma mniej parametrów (77 503 wobec 98 239) i niższą PPL, dlatego przyjąłem przewagę jakości jako ważniejszą od czasu. Pomiar czasu i liczba parametrów uzupełniają ocenę kosztu; wynik dotyczy konkretnego backendu CPU i nie stanowi uniwersalnego rankingu szybkości GRU/LSTM.

### 3.2. Dłuższy trening i checkpoint best

Budżet wybranego modelu ustaliłem przed porównaniem na **6000 aktualizacji łącznie z pilotażem**, czyli 5400 kolejnych kroków po wyborze wariantu. Oprócz dwóch walidacji pilotażowych przeprowadziłem je w krokach 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 5500 i 6000. Łącznie model zobaczył 7,680,000 pozycji treningowych; jest to budżet kroków, a nie deklaracja przejścia pełnej epoki wszystkich nakładających się okien.

![Krzywe treningu i walidacji oraz checkpoint best](krzywe_uczenia.png)

Krzywa treningowa przedstawia średnią CE z pozycji przetworzonych od poprzedniego pomiaru, przy zmieniających się wagach. Walidacyjna CE pochodzi z pełnego zbioru przy stałych wagach po danym kroku. Wartości nie są więc dwiema ocenami tego samego, zamrożonego checkpointu na train i val.

| Pomiar | CE | PPL |
| --- | --- | --- |
| Trening w odcinku kończącym się w best (6000) | 1,5504 | 4,7133 |
| Walidacja checkpointu best, krok 6000 | 1,6225 | 5,0657 |
| Test checkpointu best | 1,6823 | 5,3778 |
| Unigram (+1), walidacja | 3,3207 | 27,6810 |
| Unigram (+1), test | 3,2816 | 26,6182 |

Łączny zmierzony czas samych aktualizacji wybranego wariantu: **62,62 s**. Regularne walidacje w jego historii zajęły dodatkowo **41,80 s**; liczby nie obejmują pilotażu odrzuconego modelu, zapisu plików ani końcowej oceny testowej.

Baseline unigramowy używa częstości znaków wyłącznie z treningu, z wygładzaniem add-one dla wszystkich 95 ID, i ignoruje kontekst. Jest oceniany na tych samych celach okien co model. Rozkład jednostajny ma CE=ln(95)≈4,5539 i PPL=95. Test otworzyłem do oceny dopiero po wyborze checkpointu na podstawie walidacji; nie służył do wyboru architektury ani kroku best.

### 3.3. Sprawdzenie checkpointu w świeżej sesji

`best.pt` zawiera wagi `state_dict`, faktyczną konfigurację, `stoi`, `itos`, numer kroku, walidacyjną CE/PPL, ustawienia treningu, sumy SHA256 danych i atrybucję źródła. Konfiguracja zapisana w pliku: typ=GRU, warstwy=1, embedding=32, hidden=128, V=95, dropout=0, bidirectional=False. Model ma 77,503 parametrów.

Uruchomiłem `generuj_lab8.py` w osobnym procesie Pythona, który sam wczytał checkpoint i odtworzył architekturę oraz słownik. `load_state_dict(strict=True)` zakończyło się poprawnie. Wygenerowano 240 znaków przy temperaturze 0,8 i ziarnie 123; `<unk>` wyłączono z losowania. Generowanie w osobnym procesie dało identyczny tekst jak z tych samych wag w sesji treningowej.

**Początek:** `Winston `

**Kontynuacja po ponownym wczytaniu:**

```text
znajdowała rzeczywiście, że poprawkę, dziewczętnościwy, to dnia przez całkiem? Proli i ulionie po prawią przeszłość za kontej możliwa! — spytał w jakiś to pierw na świadomość, że zmysłość. Należy coś sprawie po przebywać to przywóry, o to w
```

## 4. Analiza i interpretacja

Walidacyjna CE wybranego modelu zmieniła się z 2,0604 po 300 krokach do minimum 1,6225. Najniższą walidacyjną stratę uzyskałem na końcu zaplanowanego budżetu. W granicach tych pomiarów nie wystąpiło trwałe pogorszenie walidacji przy dalszym spadku straty treningowej. Nie dowodzi to braku przeuczenia po dłuższym treningu; oznacza jedynie, że najlepszy z ocenionych checkpointów jest ostatnim.

Testowa PPL=5,3778 jest większa od walidacyjnej PPL=5,0657. To różne ciągłe fragmenty jednej książki, więc różnica może wynikać z tematyki, słownictwa i stylu; końcowa część zawiera również aneks o nowomowie. Nie świadczy sama w sobie o błędzie podziału. Model poprawia wynik unigramowego baseline na teście, co wspiera wniosek o użyteczności kontekstu w tym budżecie.

Niska znakowa PPL nie jest miarą poprawności całej wypowiedzi. Teacher forcing ocenia model przy prawdziwym kontekście, natomiast podczas generowania model korzysta z własnych wylosowanych znaków; błędy mogą się kumulować. W uzyskanej próbce występują poprawne słowa i elementy dialogu („spytał”), ale także błędna forma „Winston znajdowała”, nieistniejące słowo „dziewczętnościwy” i niespójne połączenia zdań. Model nauczył się części lokalnych zależności znakowych, lecz próbka nie tworzy poprawnej wypowiedzi. Próbkę trzeba więc oceniać również pod względem poprawności słów, składni i spójności znaczeniowej, a nie tylko obecności polskich liter i spacji.

Ograniczenia: jeden seed, jedna książka i tłumaczenie, dwa warianty, krótki kontekst 40 znaków oraz z góry ograniczony budżet aktualizacji. Okna silnie się pokrywają: liczba ocenionych pozycji nie oznacza tylu niezależnych znaków. Pilotaż ocenia tempo uczenia po 600 krokach; przy dłuższym równym treningu obu modeli kolejność mogłaby się zmienić. Nie wykonano dodatkowego eksperymentu z dwiema wartościami SEKW.

## 5. Wnioski

1. Porównanie architektur zachowuje korpus, podział, słownik i kolejność pełnych batchy z tego samego planu. Wybrany wariant GRU uzyskał lepszą PPL po wspólnym limicie 600 aktualizacji.
2. Dłuższy trening doprowadził do najlepszego wyniku walidacyjnego w kroku 6000: CE=1,6225, PPL=5,0657. Checkpoint został wybrany na walidacji i poprawnie ponownie wczytany.
3. Końcowa ocena na odłożonym teście wyniosła CE=1,6823, PPL=5,3778. Wynik dotyczy poziomu znaków i nie gwarantuje spójnego generowania długich tekstów.
4. Checkpoint z konfiguracją i słownikiem jest gotowy do lab 08. Dalsze kroki to powtórzenie porównania dla kilku ziaren, dłuższy wspólny budżet oraz badanie dłuższych okien i jakości generacji.

### Źródła

- Materiały prowadzących: `zadanie_07_r.pdf`, `wstep_teoretyczny_07_r.pdf`, `cwiczenie_07_r.ipynb`; dane, notebook i sprawozdanie z laboratorium 6.
- G. Orwell, „Rok 1984”, tłum. J. Fiedorczuk, Fundacja Wolne Lektury: [źródło tekstu](https://wolnelektury.pl/katalog/lektura/orwell-rok-1984/). Książka pochodzi z serwisu Wolne Lektury. [Licencja Wolnej Sztuki 1.3](https://artlibre.org/licence/lal/pl/).
- PyTorch: [CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html), [zapis i wczytywanie modeli](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html).

---

Prowadzący: dr Tomasz Cieplak / mgr inż. Patryk Marek, rok akademicki 2026/27.
