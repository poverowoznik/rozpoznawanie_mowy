# Sprawozdanie laboratoryjne

**Przedmiot:** Uczenie głębokie w systemach rozpoznawania i przetwarzania mowy  
**Zajęcia nr / temat:** 9 - Klasyfikacja tekstu i analiza sentymentu  
**Autor / grupa:** Jakub Powroźnik, Grupa 5.03  
**Data:** 10.12.2026

**Notatnik:** [cwiczenie_09_wykonane.ipynb](cwiczenie_09_wykonane.ipynb)  
**Pełna tabela zdań i predykcji:** [predykcje.csv](predykcje.csv)

## 1. Cel ćwiczenia

Porównałem polski model odniesienia Voicelab z modelem wyspecjalizowanym w finansach. Sprawdziłem, czy model domenowy lepiej rozpoznaje sentyment wiadomości finansowych i jak zachowuje się wobec wypowiedzi z codziennych sytuacji. Ocenę oparłem na ręcznych etykietach 30 własnych zdań, accuracy, macro-F1, precision/recall/F1 klas oraz analizie błędów.

**Hipoteza ustalona przed inferencją:** model finansowy uzyska większe macro-F1 na części finansowej; nie zakładałem jego przewagi na części ogólnej.

## 2. Metoda i implementacja

### 2.1. Dane i reguły oznaczania

Przygotowałem 30 krótkich, unikalnych zdań po polsku: 15 ogólnych i 15 finansowych. Są to fikcyjne przykłady napisane na potrzeby laboratorium, a nie rzeczywiste wiadomości. Wypowiedzi ogólne dotyczą m.in. gastronomii, hotelu, transportu, biblioteki, zdrowia i sprzętu. Etykiety oraz uzasadnienia zapisałem przed uruchomieniem modeli i nie poprawiałem ich po obejrzeniu wyników.

| Część | Pozytywne | Neutralne | Negatywne | Razem | Trudniejsze |
|---|---|---|---|---|---|
| Ogólna | 5 | 5 | 5 | 15 | 8 |
| Finansowa | 5 | 5 | 5 | 15 | 8 |
| Całość | 10 | 10 | 10 | 30 | 16 |

**Instrukcja oznaczania (3 zdania).** W części ogólnej oceniam wypowiedź z perspektywy jej autora/użytkownika, a w finansowej - korzyść lub stratę dla opisywanej spółki, nie emocjonalny ton wiadomości ani interes pojedynczego inwestora. W opiniach mieszanych wybieram ocenę dominującą zgodnie z końcowym osądem lub wskazanym skutkiem dla użyteczności/wyniku netto; gdy tekst nie daje podstaw do przewagi żadnej strony, przyjmuję neutralny. Negację i ironię interpretuję z całego zdania, a sam opis faktu bez wskazanej korzyści, szkody lub oceny oznaczam jako neutralny.

Uwzględniłem cztery rodzaje trudności: negację (6 zdań), ironię (2), ocenę pośrednią (4) oraz połączenie pochwały z krytyką (4). Każdy z nich występuje w obu częściach. Przykładowo brak żalu z wizyty u fryzjera jest pozytywny, a brak kredytu na spłatę zadłużenia jest negatywny - słowo „nie” nie wyznacza samo etykiety. Przy ocenach mieszanych końcowy osąd („warto było czekać”) lub konsekwencja ekonomiczna (zysk/strata netto) rozstrzygają wydźwięk.

### 2.2. Modele i ustawienia

| Rola | Model | Zakres według karty modelu |
|---|---|---|
| Odniesienie | Voicelab/herbert-base-cased-sentiment | Polski klasyfikator dostrojony na recenzjach i danych własnych |
| Domenowy | bardsai/finance-sentiment-pl-base | Polskie wiadomości finansowe; trening na tłumaczeniu Financial PhraseBank |

Źródła opisów: karty modeli [1-2]. Korzystałem z gotowych wag, bez dostrajania. Oba modele dostały te same zdania w tej samej kolejności, z zachowaniem wielkich liter i interpunkcji. Użyłem `pipeline("sentiment-analysis")`, CPU, `batch_size=8`, `truncation=True`, `max_length=256`. Ziarno PyTorch: 0. Nie wybierałem modelu ani nie zmieniałem zbioru na podstawie wyników.

**Środowisko:** Python 3.12, PyTorch 2.15.0+cpu, Transformers 4.57.6, pandas, scikit-learn, matplotlib. Pełne rewizje modeli zapisano w `metadane.json` i przypięto w notatniku.

### 2.3. Mapowanie klas i ewaluacja

Modele mają różną kolejność klas w `config.id2label`, dlatego nie można utożsamiać tych samych indeksów z tym samym sentymentem:

| Indeks | Voicelab | Model finansowy |
|---|---|---|
| 0 | negative | positive |
| 1 | neutral | neutral |
| 2 | positive | negative |

Jawne wspólne mapowanie nazw: `positive → pozytywny`, `neutral → neutralny`, `negative → negatywny`. Kod sprawdza klasy konfiguracji; nieznana nazwa powoduje błąd zamiast domyślnego przypisania neutralności.

Najważniejszy fragment ewaluacji:

```python
klasy = ["pozytywny", "neutralny", "negatywny"]
accuracy_score(gold, pred)
f1_score(gold, pred, labels=klasy, average="macro", zero_division=0)
confusion_matrix(gold, pred, labels=klasy)
classification_report(gold, pred, labels=klasy, zero_division=0)
```

Accuracy jest udziałem poprawnych odpowiedzi. Macro-F1 to średnia F1 trzech klas z równą wagą, niezależnie od liczebności. Precision opisuje trafność wskazań danej klasy, recall udział odnalezionych przykładów tej klasy, a F1 ich średnią harmoniczną. Wartości niezdefiniowane przyjmują 0. `score` modelu zapisuję w CSV, ale nie traktuję go jako miary trafności na zbiorze testowym.

## 3. Wyniki

### 3.1. Cały zbiór i podział na części

| Model | Część | Trafienia / liczba zdań | Accuracy | Macro-F1 |
| --- | --- | --- | --- | --- |
| odniesienia | całość | 19/30 | 0,6333 | 0,6256 |
| odniesienia | ogólna | 9/15 | 0,6000 | 0,5587 |
| odniesienia | finansowa | 10/15 | 0,6667 | 0,6722 |
| finansowy | całość | 25/30 | 0,8333 | 0,8375 |
| finansowy | ogólna | 11/15 | 0,7333 | 0,7249 |
| finansowy | finansowa | 14/15 | 0,9333 | 0,9327 |

Model finansowy ma na całości 6 dodatkowych trafień (+20,00 pp accuracy). W części finansowej przewaga to 4 trafienia (+26,67 pp), a w ogólnej 2 (+13,33 pp). Dodatkowy baseline przewidujący zawsze „neutralny” uzyskuje 10/30 trafień, accuracy 0,3333 i macro-F1 0,1667; oba modele wypadają lepiej.

### 3.2. Precision, recall i F1 klas - cały zbiór

| Model | Klasa | Precision | Recall | F1 | Liczebność |
| --- | --- | --- | --- | --- | --- |
| odniesienia | pozytywny | 0,5333 | 0,8000 | 0,6400 | 10 |
| odniesienia | neutralny | 0,6667 | 0,4000 | 0,5000 | 10 |
| odniesienia | negatywny | 0,7778 | 0,7000 | 0,7368 | 10 |
| finansowy | pozytywny | 1,0000 | 0,7000 | 0,8235 | 10 |
| finansowy | neutralny | 0,6667 | 1,0000 | 0,8000 | 10 |
| finansowy | negatywny | 1,0000 | 0,8000 | 0,8889 | 10 |

### 3.3. Macierze pomyłek 3 × 3

Wiersze: etykiety ręczne. Kolumny: predykcje. Kolejność obu osi: pozytywny, neutralny, negatywny.

**Voicelab - odniesienie**

| Ręczna / predykcja | pozytywny | neutralny | negatywny |
| --- | --- | --- | --- |
| pozytywny | 8 | 1 | 1 |
| neutralny | 5 | 4 | 1 |
| negatywny | 2 | 1 | 7 |

**bardsai - model finansowy**

| Ręczna / predykcja | pozytywny | neutralny | negatywny |
| --- | --- | --- | --- |
| pozytywny | 7 | 3 | 0 |
| neutralny | 0 | 10 | 0 |
| negatywny | 0 | 2 | 8 |

![Macierze pomyłek obu modeli](macierze_pomylek.png)

Pełna tabela 30 zdań, podziału, etykiet ręcznych, obu predykcji, rodzajów trudności i uzasadnień znajduje się w `predykcje.csv` oraz w wykonanym notatniku. CSV zawiera również surowe etykiety i wyniki softmax obu modeli.

## 4. Analiza i interpretacja

### 4.1. Pięć przypadków błędnych lub rozbieżnych

Możliwe przyczyny poniżej są interpretacją wyników, nie dowodem mechanizmu działania modeli - nie przeprowadzałem analizy uwagi ani wyjaśniania predykcji.

**O04. Po naprawie rower znów hamuje od razu, nawet na mokrej drodze.**

Ręczna: **pozytywny**; Voicelab: **negatywny**; finansowy: **neutralny**. Trudność: ocena pośrednia.

Po naprawie odzyskana skuteczność hamowania jest korzyścią dla użytkownika, stąd etykieta pozytywna. Oba modele jej nie rozpoznają. Możliwym wyjaśnieniem jest skojarzenie mokrej drogi z ryzykiem u Voicelab i rzeczowy styl zdania dla modelu finansowego; tej hipotezy nie potwierdza samo wyjście modelu.

**O05. Na stolik czekaliśmy długo, ale jedzenie było znakomite i warto było czekać.**

Ręczna: **pozytywny**; Voicelab: **pozytywny**; finansowy: **neutralny**. Trudność: pochwała z krytyką.

Końcowy osąd „warto było czekać” rozstrzyga opinię mieszaną na korzyść posiłku. Voicelab trafia, a model finansowy pomija ocenę lub neutralizuje połączenie zalety i wady. To przykład ograniczenia modelu domenowego poza finansami.

**F03. Koszty obsługi długu spółki spadły mimo wzrostu stóp procentowych.**

Ręczna: **pozytywny**; Voicelab: **neutralny**; finansowy: **pozytywny**. Trudność: ocena pośrednia.

Spadek kosztów obsługi długu jest korzystny dla spółki mimo wzrostu stóp. Model finansowy rozpoznaje tę korzyść, podczas gdy Voicelab uznaje wiadomość za neutralną. Wynik jest zgodny z oczekiwaniem, że wiedza o zależnościach finansowych może pomagać w ocenie pośredniej.

**F13. Spółka nie otrzymała kredytu potrzebnego do spłaty wymagalnego zadłużenia.**

Ręczna: **negatywny**; Voicelab: **neutralny**; finansowy: **neutralny**. Trudność: negacja.

Nieuzyskanie kredytu potrzebnego do spłaty wymagalnego zadłużenia stawia spółkę w niekorzystnej sytuacji. Oba modele odpowiadają neutralnie. Możliwa trudność to negacja otrzymania finansowania i konieczność uwzględnienia celu kredytu. Jest to jedyny błąd modelu finansowego w jego domenie.

**F15. Świetny wynik: spółka właśnie straciła największego odbiorcę i grozi jej bankructwo.**

Ręczna: **negatywny**; Voicelab: **pozytywny**; finansowy: **negatywny**. Trudność: ironia.

Fraza „Świetny wynik” jest ironiczna, bo dalsza część opisuje utratę klienta i zagrożenie bankructwem. Voicelab może nadmiernie ważyć pozorną pochwałę; model finansowy trafnie oznacza całość jako negatywną. Ten pojedynczy przykład nie dowodzi ogólnej odporności na ironię.

### 4.2. Które klasy są mylone?

Voicelab ma największy problem z neutralnością: rozpoznaje 4/10 neutralnych przykładów (recall 0,40), pięć ocenia jako pozytywne, a jedno jako negatywne. Niska precision klasy pozytywnej (0,5333) oznacza, że wiele jego pozytywnych wskazań jest fałszywych. Z dziesięciu ręcznie negatywnych zdań dwa uznaje za pozytywne, jedno za neutralne.

Model finansowy poprawnie rozpoznaje wszystkie 10 zdań neutralnych, ale na neutralne zmienia trzy pozytywne i dwa negatywne. Stąd recall neutralnej wynosi 1,00, lecz precision tylko 0,6667. Jego cztery błędy poza domeną dotyczą O02, O04, O05 i O14; jedyny błąd w finansach to F13. Model finansowy nie popełnia na tej próbce pomyłek pozytywny ↔ negatywny, ale część ocen zastępuje neutralnością.

W F13 finansowy `score` dla błędnej odpowiedzi neutralnej wynosi około 0,999968. Tak wysoki softmax nie gwarantuje poprawności i nie powinien zastępować testu na ręcznych etykietach.

### 4.3. Domena i ograniczenia

Oba modele osiągnęły wyższe macro-F1 na części finansowej niż ogólnej: Voicelab 0,6722 vs 0,5587, model finansowy 0,9327 vs 0,7249. Na tej próbce model domenowy wygrywa w obu częściach, z większą przewagą w finansach. Hipoteza o jego przewadze we własnej domenie jest wsparta wynikami; nie zaobserwowałem spadku poniżej modelu odniesienia poza domeną.

Nie da się jednak przypisać całej przewagi wyłącznie specjalizacji: porównuję dwa gotowe modele z różnym dostrajaniem, a nie kontrolowany eksperyment zmieniający tylko domenę treningu. Wysokie wyniki na finansach mogą również odzwierciedlać dobór konkretnych zdań. Sam fakt, że oba modele lepiej wypadają na części finansowej, nie dowodzi, że ta domena jest ogólnie łatwiejsza.

Próbka jest mała: w części liczącej 15 zdań jedno trafienie zmienia accuracy o 6,67 pp, a w całym zbiorze o 3,33 pp. Zbiór stworzyła i oznaczyła jedna osoba; brak niezależnego anotatora, oceny zgodności i reprezentatywnego losowania z realnych tekstów. Nie wyliczam istotności statystycznej ani nie tworzę ogólnego rankingu modeli na podstawie 30 zdań.

## 5. Wnioski

1. Model finansowy uzyskał na całości accuracy 0,8333 i macro-F1 0,8375, wobec 0,6333 i 0,6256 dla Voicelab. Oba modele przewyższyły baseline stałej klasy.
2. W finansach model domenowy trafił 14/15 zdań, a odniesienia 10/15. Poza domeną uzyskał 11/15 wobec 9/15. Wyniki wspierają przydatność specjalizacji na tej próbce, z zastrzeżeniem różnic między modelami i małej liczebności.
3. Błędy mają różny charakter: Voicelab często dopisuje pozytywny wydźwięk do neutralnych faktów, a model finansowy neutralizuje część codziennych opinii. Negacja połączona ze skutkiem ekonomicznym pozostaje problemem obu modeli w F13.
4. Kolejny krok to większy, niezależny zbiór, drugi anotator oraz osobna ocena negacji, ironii i ocen mieszanych. Przed zastosowaniem wyników `score` do progowania decyzji należałoby sprawdzić kalibrację na osobnym zbiorze.

