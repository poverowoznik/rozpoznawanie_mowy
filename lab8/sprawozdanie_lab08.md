# Sprawozdanie laboratoryjne

**Przedmiot:** Uczenie głębokie w systemach rozpoznawania i przetwarzania mowy  
**Zajęcia nr / temat:** 8 - Projekt generacyjny, część 3: generowanie i ocena tekstu  
**Autor / grupa:** Jakub Powroźnik, Grupa 5.03  
**Data:** 10.12.2026


## 1. Cel ćwiczenia

Sprawdziłem wpływ początku tekstu, temperatury, top-k i top-p na kontynuacje własnego Char-RNN z laboratorium 7. Porównałem krótki i długi początek o wspólnej końcówce, a następnie zestawiłem model znakowy z polskim papuGaPT2 dla początku zgodnego z korpusem i spoza jego tematyki. Oceniam wygenerowane kontynuacje: związek z początkiem, pisownię, spójność i powtórzenia.

## 2. Metoda i implementacja

### 2.1. Model i checkpoint

Wczytałem `best.pt` z lab 07 przez `torch.load(..., weights_only=True, map_location="cpu")`. Konfiguracja odtwarza układ **Embedding(95, 32) → GRU(32, 128; 1 warstwa) → Linear(128, 95)**. Model ma 77 503 parametry, dropout=0 i jest jednokierunkowy. Użyłem zapisanych `stoi` i `itos`, bez tworzenia nowego słownika. `load_state_dict(strict=True)` sprawdza zgodność wag; generowanie odbywa się w `eval()` i `torch.inference_mode()`.

Checkpoint pochodzi z kroku 6000, wybranego na walidacji w lab 07; zapisane tam **SEKW=40** jest zgodne ze sprawozdaniem z lab 07. SHA256 checkpointu: `4e473cd263d9255c1479293b28e520df3c12ff83d6809b4c44e142c491b50bb8`. Model był uczony na polskim przekładzie „Roku 1984” G. Orwella, przygotowanym na lab 06. W lab 08 nie aktualizuję wag.

### 2.2. Początki tekstu

W tabeli używam zapisu `repr`: widoczna spacja przed końcowym apostrofem należy do początku i jest liczona w długości.

| ID | Początek | Liczba znaków |
|---|---|---|
| zgodny_krotki | `'Winston patrzył '` | 16 |
| inny_temat | `'Kucharz gotował '` | 16 |
| zgodny_dlugi | `'W mroku stał teleekran. Winston patrzył '` | 40 |

Początki ułożyłem samodzielnie. Winston i teleekran pasują do tematyki korpusu; gotowanie jest odmiennym tematem. Długi początek zawiera 24 dodatkowe znaki z przodu i kończy się całym krótkim początkiem. Kod potwierdza długość dokładnie SEKW oraz obecność wszystkich znaków w słowniku. Cały początek przechodzi przez GRU; nie przycinam go do ostatnich znaków. Potem model otrzymuje kolejne wygenerowane ID i zachowany stan rekurencji.

### 2.3. Ustawienia generowania

| Wariant | Temperatura | Filtr | Próby na początek |
|---|---|---|---|
| Greedy | - | argmax logitów | 1 |
| Próbkowanie | 0,3; 0,8; 1,0; 1,5; 2,0 | brak | 3 dla każdej temperatury |
| Top-k | 1,0 | k=5 | 3 |
| Top-p | 1,0 | p=0,9 | 3 |

Ziarna wszystkich prób losowych: **0, 1 i 2**, ustawiane od nowa przed każdą próbą. Własną dodatkową temperaturą jest **2,0 > 1,5**. Każda próba dopisuje dokładnie **150 nowych znaków**, bez wliczania początku. Daje to 22 próby na początek i **66 próbek Char-RNN**. Greedy nie korzysta z losowania.

Temperatura skaluje logity przez dzielenie przez T. Top-k pozostawia dokładnie pięć indeksów o największych logitach. Top-p pozostawia najmniejszy uporządkowany zbiór, którego masa po softmaxie osiąga 0,9; po filtracji rozkład jest ponownie normalizowany. `<unk>` jest wykluczony z wyboru we wszystkich wariantach, również greedy. Nie stosuję blokady 3-gramów ani kary za powtórzenia. Punkt odniesienia dla obu filtrów to T=1,0 bez filtra.

**Środowisko:** Python 3.12.16, PyTorch 2.15.0+cpu, Transformers 4.57.6, CPU, 4 wątki. W notatniku zachowano wszystkie próbki, ustawienia i kontrole; wyniki pomocnicze zapisują się w `wyniki_lab8`.

## 3. Wyniki

W przytoczeniach `[…]` oznacza pominiętą końcówkę. Pokazuję fragmenty kontynuacji, a nie sam początek; pełne 150 znaków każdej próby jest w notatniku. Jako podstawowe ilustracje porównań stosuję seed=0, a wpływ ziarna omawiam również dla 1 i 2.

### 3.1. Temperatura i powtórzenia

Pomocniczo policzyłem udział powtórzonych trójek znaków: `100 × (1 − liczba różnych 3-gramów / liczba wszystkich 3-gramów)`. Liczę go wyłącznie w 150-znakowej kontynuacji. To opis powtarzalności, nie ocena poprawności językowej: również poprawny polski tekst powtarza naturalne trójki znaków.

| Wariant | Liczba próbek | Śr. różnych znaków | Śr. powtórzeń 3-gramów [%] |
| --- | --- | --- | --- |
| greedy | 3 | 8,00 | 93,24 |
| T=0.3 | 9 | 26,89 | 26,50 |
| T=0.8 | 9 | 30,56 | 11,34 |
| T=1.0 | 9 | 30,11 | 6,68 |
| T=1.5 | 9 | 35,78 | 3,00 |
| T=2.0 | 9 | 39,33 | 2,93 |
| top-k=5 | 9 | 28,33 | 14,94 |
| top-p=0.9 | 9 | 29,33 | 11,26 |

Greedy dla wszystkich trzech początków przechodzi w tę samą pętlę:

```text
się z przez przez przez przez przez przez przez przez przez przez przez przez przez przez przez […]
```

**Niższa temperatura - ten sam krótki początek, seed=0**

T=0,3:

```text
się jest się przeciwko i pod przed czarnych razem po prostu powietrze na klasy, że na podstawała się w przestrzeń z […]
```

T=0,8:

```text
w odjęła się pracować go robić!

Winston czy ciało obsekumast w lesie, w którym straszność. Za cię przyletało mu […]
```


**Dodatkowa wysoka temperatura - ten sam krótki początek, seed=0**

T=1,5:

```text
liniją, dełat takiala gęźnię!”!

0uchwała na chodzowych! A
sfół będzie sprawiinku rękę Albyfialny, pracyby […]
```

T=2,0:

```text
liodjękr fłaszalicala żęby czowmby, że… Uchyrcy; OWcesy!”,
sfowaliciuwes jak inku; Opurolu., aż w spęcclbokbudzavła […]
```


Przy T=0,3 częściej występują rozpoznawalne wyrazy, ale tekst ma złą składnię i wraca do „się”, „przez”, „powietrze”. Ten problem pojawia się przy wszystkich trzech ziarnach. T=0,8 ogranicza powtarzalność, lecz nadal tworzy niepoprawne słowa i relacje między nimi. Przy T=1,0 częściej pojawiają się formy typu „dełat”, „takieli”, „wruskie”.

T=1,5 i 2,0 dają niewiele powtórzonych trójek, ale dużo uszkodzonych wyrazów. Wzrost z 1,5 do 2,0 zwiększa średnią liczbę różnych znaków z 35,78 do 39,33, a powtarzalność spada już tylko z 3,00% do 2,93%. Nie jest to poprawa języka: przy seed=0 pojawia się ciąg „liodjękr fłaszalicala”, przy seed=1 „Standów nudam”, a przy seed=2 „Blornym; trza alsuowych”. Pogorszenie nie dotyczy więc tylko jednej wybranej próby.

### 3.2. Filtry względem T=1,0 bez filtra


**Porównanie top-k - zgodny krótki początek, seed=0**

T=1,0 bez filtra:

```text
linije, dełat takieli życia rogondyna nieco ropamiających, szczelina w sprawiinku przerożu. Umiał spędziło budziła […]
```

T=1,0, top-k=5:

```text
w ktoś prawie w końla widzięcia była ten czy to z noga poranię. Nie wyszera się wierszy sprawiała spędziło się z […]
```


**Porównanie top-p - zgodny krótki początek, seed=1**

T=1,0 bez filtra:

```text
się, ją dziesinowanuje być jak wruskie, słowa do rękę z całym ramię rewięsców, które rodzaju stała żyły rozstanąły […]
```

T=1,0, top-p=0,9:

```text
się, jeśli skadził przebić, jak zniknąć, staliśmy w przeciecznie wierenkę prawie wierzchnąć miało dwójmyślania […]
```


Filtry częściej zatrzymują znane lokalne połączenia, lecz nie naprawiają semantyki ani całej składni. Top-k nadal daje błędy („końla”, „widzięcia”), a top-p np. „skadził” i „wierenkę”. Średni udział powtórzonych trójek wzrasta z 6,68% bez filtra do 14,94% przy top-k i 11,26% przy top-p. Jest to zgodne z ograniczeniem zbioru kandydatów, ale sam wzrost wskaźnika nie oznacza, że każdy filtr tworzy pętlę.

### 3.3. Dodatkowy kontekst

Przy identycznych ustawieniach i ziarnach porównałem 22 pary krótkiego i długiego początku: **21/22 kontynuacje są identyczne znak w znak**. Dotyczy to greedy oraz wszystkich prób T=0,8, T=1,0, T=1,5, T=2,0, top-k i top-p. W T=0,3 identyczne są próby z seed=0 i 1; różni się tylko seed=2.


**Jedyna różniąca się para - T=0,3, seed=2**

Początek krótki:

```text
się na przed czarno na od przez tylko trzech za przez całem z pod strachu przez całkiem w której przez całem pod […]
```

Początek długi:

```text
się na to w potrzebne powiedział się z podstawowy, powiedział pod strachu. Nie wyraz tylko za pod stronie podejrzeć […]
```


Ta różnica nie daje spójnego rozwinięcia sceny ani lepszego wykorzystania teleekranu. Nie zaobserwowałem korzyści z dopisania kontekstu dla tego checkpointu. Nie wynika z tego, że wcześniejsze znaki nigdy nie wpływają na GRU: cały początek został przetworzony, ale przy wspólnej 16-znakowej końcówce w tych próbach nie zmienił wybranych znaków w większości par. Bez badania stanów ukrytych nie rozstrzygam mechanizmu tej zbieżności.

### 3.4. Char-RNN a papuGaPT2

Użyłem **flax-community/papuGaPT2**, rewizji `092abd8591c2fd021a1a32d9d51c49a3b6b3786a`, bez dostrajania. Oba krótkie początki i ziarna 0, 1, 2 są takie same jak dla Char-RNN. Efektywne ustawienia papuGaPT2: `do_sample=True`, T=1,0, top-p=0,9, **top-k=0**, num_beams=1, repetition_penalty=1, no_repeat_ngram_size=0. Jawna konfiguracja wyłącza domyślny top-k. Limit wynosi 120 nowych tokenów, a porównanie obejmuje pierwsze 150 nowych znaków po zdekodowaniu samych wygenerowanych ID. Wszystkie sześć prób przekroczyło tę długość; obcięcie może kończyć się w środku wyrazu.


**Początek 'Winston patrzył ', seed=0, T=1,0, top-p=0,9**

Char-RNN:

```text
w odjęła poluwiającej widzięcia była jest na chwilach podrasz wszelkiej brakowała się pod wiedząc sprawieta. Nie ma po drzwi dopuszczone zastopa. […]
```

papuGaPT2:

```text
łkając a potem w stronę hotelu. Obejmował go chłodny, zamykał oczy i powiedział: - Nie, proszę się nie stresować. - Biegła do bramy, otworzyła […]
```


**Początek 'Kucharz gotował ', seed=0, T=1,0, top-p=0,9**

Char-RNN:

```text
w odjęła poluwiającej widzięcia była jest na chwilach podrasz wszelkiej brakowała się pod wiedząc sprawieta. Nie ma po drzwi dopuszczone zastopa. […]
```

papuGaPT2:

```text
˝agnieszka˝ kraft gratin. Nieco trudniejszą przeszkodą było wkroczenie do gospody na kiełbaskę z kiełbaskami amerkańską. Do stołu trafiło […]
```


Dla Winstona papuGaPT2 buduje dłuższe rozpoznawalne frazy („w stronę hotelu”, „otworzyła furtkę”), ale zmienia podmiot i nie utrzymuje logicznie sceny. Char-RNN już w pierwszych wyrazach tworzy „poluwiającej widzięcia”, bez czytelnej kontynuacji patrzenia. Dla kucharza papuGaPT2 przy seed=0 nawiązuje do gospody i kiełbasy, lecz powtarza „kiełbaskę z kiełbaskami” i popełnia błąd „amerkańską”. Char-RNN przy tym samym ziarnie daje dokładnie tę samą kontynuację co dla Winstona, więc nie podtrzymuje odrębnego tematu.

Przewaga gotowego modelu nie jest stała: dla kucharza przy seed=2 papuGaPT2 zaczyna od „very belief” i przechodzi do „Ladies Night” oraz hip-hopu, całkiem porzucając gotowanie. Przy seed=1 występują uszkodzone formy i dziwne znaki; również dla Winstona pojawiają się błędy. Wszystkie te próby są zachowane w notatniku. Więcej rozpoznawalnych fraz w wybranych przykładach nie oznacza poprawności każdej wypowiedzi ani prawdziwości zawartych twierdzeń.

## 4. Analiza i interpretacja

### 4.1. Skala, tokenizacja i dane treningowe

| Cecha | Własny Char-RNN | papuGaPT2 |
| --- | --- | --- |
| Architektura | GRU, 1 warstwa | GPT-2, 12 warstw |
| Parametry | 77 503 | 124 439 808 |
| Jednostka generowania | znak | token byte-level BPE |
| Rozmiar słownika | 95 ID (w tym <unk>) | 50 257 tokenów |
| Krótki początek: Winston | 16 znaków | 4 tokenów BPE |
| Krótki początek: kucharz | 16 znaków | 6 tokenów BPE |
| Dane treningowe | jedna książka; korpus z lab 06 | polska część OSCAR według karty modelu |

Liczby parametrów i tokenów początków odczytałem z wczytanych modeli i tokenizera. Informacje o danych i tokenizacji papuGaPT2 pochodzą z karty modelu. Większy model i tokenizacja BPE sprzyjają generowaniu dłuższych rozpoznawalnych jednostek, ale porównanie nie izoluje wpływu samej architektury: równocześnie różnią się skala, dane i trening. Ta sama wartość top-p ogranicza rozkład po znakach w GRU, a po tokenach w GPT-2. Te same numery ziaren nie oznaczają równoważnych losowań w tych różnych przestrzeniach.

### 4.2. Ocena jakości i ograniczenia

Własny model dość dobrze odwzorowuje lokalny wygląd polskiego tekstu, lecz nie daje spójnych 150-znakowych wypowiedzi. Sama regulacja temperatury i filtrów zmienia wybór znaków, a nie wiedzę ani pojemność wytrenowanego modelu. W szczególności niska powtarzalność przy T=2,0 to efekt rozproszenia losowania, nie dowód lepszej treści.

Dodatkowy kontekst nie poprawił wyników w ocenionych parach. Również odmienny temat nie jest utrzymywany przez Char-RNN. Gotowy model częściej produkuje rozpoznawalne frazy i czasami nawiązuje do początku, ale przykłady spoza tematu pokazują ograniczenia krótkiego promptu i próbkowania.

Badanie obejmuje trzy własne początki, trzy ziarna i krótkie kontynuacje. Ocena pisowni, tematyki i spójności jest jakościowa, dokonana przez jednego oceniającego, bez niezależnej rubryki i zgodności anotatorów. Nie wyprowadzam z niej ogólnego rankingu modeli. Obcięte końcówki próbek nie są samodzielnym dowodem błędu pisowni. Nie realizowałem dodatkowej blokady 3-gramów; byłaby osobnym eksperymentem.

## 5. Wnioski

1. Greedy wpada w powtarzanie „przez” dla wszystkich trzech początków. Próbkowanie ogranicza tę degenerację, ale nie usuwa błędów językowych i braku spójności.
2. T=0,3 daje więcej częstych wyrazów i powtórzeń; T=1,5 oraz 2,0 zwiększają różnorodność kosztem pisowni. Efekt wysokiej temperatury jest widoczny przy wszystkich trzech ziarnach.
3. Top-k=5 i top-p=0,9 względem T=1,0 bez filtra ograniczają losowanie, lecz nie gwarantują poprawności. Dodatkowe 24 znaki kontekstu nie dały obserwowalnej korzyści: 21 z 22 kontynuacji było identycznych.
4. papuGaPT2 częściej tworzy dłuższe rozpoznawalne frazy, ale również powtarza wyrazy, popełnia błędy i zmienia temat. Porównanie trzeba interpretować z uwzględnieniem różnych tokenizacji, danych i skali modeli.
5. Do dalszych prób własnym checkpointem wybrałbym **T=0,8 bez filtra**, jako kompromis: wyraźnie mniej powtórzeń niż przy T=0,3 i bez tak silnego uszkadzania form jak przy T=1,5-2,0. Nie traktowałbym jednak uzyskanych kontynuacji jako gotowego tekstu; potrzebny jest lepszy model lub dalszy trening, a nie tylko zmiana dekodowania.