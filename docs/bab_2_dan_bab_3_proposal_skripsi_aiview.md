## BAB 2. LANDASAN TEORI DAN TINJAUAN PUSTAKA

### 2.1 Landasan Teori

Guna memberikan dasar ilmiah yang kuat dalam pengembangan model prediksi kepribadian, bagian ini memaparkan teori yang menjadi acuan dalam pengolahan fitur visual dan audio secara terintegrasi. Penelitian ini mengadopsi konsep Big Five Personality atau yang sering dikenal dengan akronim OCEAN (*Openness, Conscientiousness, Extraversion, Agreeableness, Neuroticism*) sebagai kerangka kerja utama dalam mengukur dan memetakan karakteristik psikologis kandidat melalui rekaman wawancara.

Model Big Five Personality membagi kepribadian manusia ke dalam lima dimensi spektrum yang luas, di mana masing-masing dimensi merepresentasikan variasi pola perilaku, pikiran, dan respons emosional individu terhadap lingkungannya. Dalam sistem AIView, kelima dimensi ini tidak dinilai melalui kuesioner konvensional, melainkan diprediksi secara otomatis berdasarkan manifestasi perilaku eksternal kandidat yang terekam selama proses wawancara.

#### 2.1.1 Model Big Five Personality Traits

Model Big Five Personality, atau yang secara luas dikenal sebagai model OCEAN, merupakan taksonomi kepribadian yang paling diakui secara saintifik dalam ranah psikologi modern dan riset komputasi kepribadian (Angelini, 2023; von Bergen & Diestel, 2024). Model ini mengasumsikan bahwa karakter manusia dapat dipetakan ke dalam lima dimensi independen yang bersifat universal, yaitu Openness to Experience, Conscientiousness, Extraversion, Agreeableness, dan Neuroticism (Mccrae et al., 1992). Dalam pengembangan sistem AIView, model OCEAN diintegrasikan sebagai *ground truth* atau label target numerik untuk memprediksi kecenderungan perilaku serta karakteristik kandidat dalam lingkungan profesional.

> *[Gambar 1 Big Five Personality Traits]*

Berdasarkan penelitian dari Kang et al., (2023), dimensi OCEAN memiliki relevansi yang signifikan terhadap hierarki dan status pekerjaan di dunia profesional. Dalam sistem AIView, pengukuran kelima dimensi Big Five dilakukan menggunakan pendekatan *Supervised Learning*. Di mana model secara otomatis mempelajari pola representasi fitur temporal yang diekstrak oleh *feature extractor* (VGG-Face dan VGGish), kemudian memetakan korelasi non-linear tersebut terhadap *ground truth* nilai OCEAN melalui bobot arsitektur jaringan saraf.

Secara teoretis, indikator perilaku komputasi yang terkandung dalam pemrosesan tiap dimensi (Kang et al., 2023) tersebut diuraikan sebagai berikut:
a. **Openness to Experience** mencerminkan keterbukaan intelektual, kreativitas, imajinasi, dan preferensi terhadap variasi atau hal-hal baru.  
b. **Conscientiousness** melibatkan karakteristik keteraturan, kedisiplinan diri, sifat berorientasi pada pencapaian, serta penuh kehati-hatian.  
c. **Extraversion** mencakup sifat sosial, keaktifan berinteraksi, ketegasan diri, dan kecenderungan untuk memproyeksikan emosi positif.  
d. **Agreeableness** menggambarkan tingkat keramahan, kepatuhan, kepercayaan, dan kecenderungan untuk bersikap kooperatif dengan orang lain.  
e. **Neuroticism** merepresentasikan tingkat stabilitas emosional seseorang. Individu dengan tingkat *neuroticism* yang tinggi cenderung lebih sensitif terhadap emosi negatif seperti kecemasan, rasa tidak aman, dan depresi.  

#### 2.1.2 Teori Thin Slices of Behavior

Teori ini menjelaskan bahwa karakteristik kepribadian seseorang dapat diprediksi melalui pengamatan perilaku dalam durasi yang sangat singkat. Konsep yang diperkenalkan oleh Nalini Ambady & Robert Rosenthal (1992) ini menunjukkan bahwa manusia mampu membentuk penilaian sosial yang valid hanya dari potongan kecil perilaku, seperti ekspresi wajah, intonasi suara, gestur tubuh, maupun pola komunikasi dalam beberapa detik pertama interaksi (Schmalzle et al., 2026). Penelitian empiris dalam teori ini membuktikan bahwa observasi singkat, bahkan kurang dari 10 detik, sudah mampu menghasilkan prediksi yang cukup akurat terhadap aspek kepribadian, kompetensi, hingga kondisi emosional seseorang.

Meskipun landasan teoretis psikologi menetapkan ambang batas bawah pengamatan psikometrik berada pada rentang di bawah 10 detik, penelitian ini secara sengaja menggunakan basis data berstandarisasi durasi 15 detik. Penerapan durasi 15 detik ini berfungsi sebagai jembatan (*bridge*) antara efisiensi teori psikologi *thin slices* dengan pemenuhan syarat batas kestabilan data (*data stability*) yang dibutuhkan oleh arsitektur multimodal deep learning modern. Durasi ekstra 5 detik di atas ambang batas teori tersebut bertindak sebagai buffer komputasi yang krusial untuk memenuhi kebutuhan teknis pemrosesan sinyal digital dan ekstraksi fitur multimodal pada sistem kecerdasan buatan, antara lain:
a. **Ekstraksi Fitur Visual (VGG-Face)**: Memastikan algoritma mendapatkan jumlah *frames* visual yang representatif guna menangkap transisi perubahan ekspresi mikro (*micro-expressions*) pada wajah secara halus dan kontinu.  
b. **Ekstraksi Fitur Audio (VGGish)**: Memberikan ruang durasi yang cukup bagi arsitektur untuk mengekstrak spektrogram akustik suara tanpa mengalami pemotongan sinyal (*truncated signal*).  

#### 2.1.3 Pengolahan Data

Pengolahan data yang digunakan pada penelitian ini meliputi serangkaian tahapan komputasi multimodal yang terintegrasi secara sistematis. Untuk menghasilkan representasi fitur yang kaya dan memiliki validitas tinggi dari rekaman video wawancara, proses pengolahan data dirancang secara sistematis ke dalam dua aliran pemrosesan utama (*dual-stream architecture*), yaitu aliran pemrosesan visual (*visual stream*) dan aliran pemrosesan audio (*audio stream*).

##### 2.1.3.1 Visual Stream (OpenCV & VGG-Face)

Pada tahapan visual, proses yang dilakukan meliputi ekstraksi *frame* video, *preprocessing* citra wajah, dan ekstraksi fitur visual menggunakan model VGG-Face. Tahap *preprocessing* dilakukan dengan mengambil beberapa *frame* dari video, kemudian mengubah ukuran citra menjadi $224 \times 224$ piksel agar sesuai dengan dimensi input standar model VGG-Face.

**a. Open Source Computer Vision Library (OpenCV)**  
OpenCV merupakan *open-source library* yang digunakan untuk pemrosesan citra digital dan *computer vision* (Bradski, 2000). OpenCV menyediakan berbagai fungsi untuk pengolahan gambar dan video, seperti pembacaan video, ekstraksi *frame*, manipulasi citra, deteksi wajah, hingga transformasi ukuran citra. Library ini banyak digunakan dalam pengembangan sistem berbasis *machine learning* dan *deep learning* karena memiliki performa yang efisien serta mendukung berbagai framework AI.

Dalam penelitian ini, OpenCV digunakan pada tahap *preprocessing* visual yang meliputi pembacaan file video, ekstraksi *frame* pada interval tertentu, deteksi lokasi wajah pada setiap *frame*, serta proses *cropping* pada area wajah yang terdeteksi. Area wajah tersebut kemudian diubah ukurannya (*resizing*) menjadi $224 \times 224$ piksel agar sesuai dengan dimensi input standar pada arsitektur VGG-Face. Proses deteksi dan *cropping* wajah dilakukan untuk memastikan bahwa model hanya memproses area wajah kandidat sehingga ekstraksi fitur visual seperti ekspresi wajah, gerakan mata, dan karakteristik nonverbal lainnya dapat dilakukan secara lebih optimal dan terfokus.

**b. VGG-Face**  
VGG-Face merupakan arsitektur Deep Convolutional Neural Network (DCNN) yang dikembangkan khusus untuk tugas pengenalan wajah (*face recognition*). Model ini dikembangkan berdasarkan arsitektur VGGNet dan dilatih menggunakan jutaan citra wajah sehingga mampu mempelajari karakteristik visual wajah secara mendalam (Parkhi et al., n.d.). VGG-Face banyak digunakan dalam berbagai penelitian *computer vision* karena memiliki kemampuan yang baik dalam mengekstraksi representasi fitur wajah yang kompleks dan informatif.

> *[Gambar 2 VGG-Face Architecture]*  
> *[Gambar 3 Layer Details in VGG-Face]*

Dalam penelitian ini, VGG-Face digunakan sebagai *feature extractor* untuk mengekstraksi fitur visual dari *frame* video. Ini diperlukan agar citra dapat diproses melalui lapisan *convolutional* untuk mempelajari pola visual seperti ekspresi wajah, struktur wajah, gerakan mata, dan karakteristik nonverbal lainnya yang berkaitan dengan perilaku individu di dalam video. Pada penelitian ini, fitur visual diambil dari lapisan Fully Connected 7 (FC7) yang menghasilkan vektor embedding berdimensi 4096. Embedding tersebut diambil karena mampu merepresentasikan informasi visual wajah yang lebih mendalam sehingga dapat membantu proses prediksi kepribadian individu berdasarkan ekspresi dan perilaku nonverbal selama wawancara berlangsung.

##### 2.1.3.2 Audio (VGGish)

VGGish merupakan model *deep learning* berbasis arsitektur VGG yang dikembangkan untuk analisis dan ekstraksi fitur audio. Model ini dilatih menggunakan dataset AudioSet sehingga mampu mempelajari berbagai karakteristik akustik dari sinyal suara (Hershey et al., 2017). VGGish banyak digunakan dalam penelitian *audio understanding* karena memiliki kemampuan untuk mengubah sinyal audio mentah menjadi representasi numerik (*embedding*) yang lebih ringkas namun tetap mempertahankan informasi penting dari audio (Jia et al., 2020).

> *[Gambar 4 Mel Spectrogram]*  
> *[Gambar 5 VGGish system architecture (Salamea-Palacios et al., 2023)]*

Dalam penelitian ini, VGGish digunakan untuk mengekstraksi fitur akustik dari audio. Sebelum diproses oleh model, sinyal audio terlebih dahulu melalui tahap *preprocessing*, seperti konversi format audio, normalisasi, dan transformasi menjadi log Mel-spectrogram. Representasi tersebut digunakan karena mampu menggambarkan distribusi frekuensi dan energi suara sesuai dengan karakteristik pendengaran manusia. Selanjutnya, VGGish memproses data audio dalam segmen berdurasi sekitar 0,96 detik untuk menghasilkan embedding audio berdimensi 128.

Embedding yang dihasilkan merepresentasikan berbagai karakteristik suara, seperti intonasi, energi bicara, ritme, tempo, dan pola komunikasi kandidat selama wawancara berlangsung. Fitur-fitur tersebut memiliki keterkaitan dengan kondisi emosional dan karakteristik kepribadian individu, seperti tingkat kepercayaan diri, stabilitas emosi, maupun kemampuan komunikasi. Dalam sistem AIView, embedding audio dari VGGish digunakan sebagai input pada model Bi-LSTM untuk membantu proses analisis temporal dan prediksi kepribadian kandidat secara lebih komprehensif melalui pendekatan multimodal.

#### 2.1.4 Arsitektur Deep Learning

Setelah melalui tahapan *preprocessing* untuk ekstraksi fitur visual dan audio, proses dilanjutkan ke tahap pemodelan menggunakan arsitektur Deep Learning. Arsitektur deep learning yang dirancang dalam penelitian ini mengadopsi pendekatan jaringan saraf multimodal berbasis waktu (*multimodal temporal neural network*), yang secara spesifik diimplementasikan menggunakan arsitektur Bidirectional Long Short-Term Memory (Bi-LSTM). Pemilihan komponen temporal berbasis Bi-LSTM ini didasarkan pada karakteristik data wawancara yang bersifat sekuensial, di mana pola ekspresi wajah, intonasi suara, dan dinamika bicara kandidat memiliki ketergantungan konteks antar-waktu yang kuat. Arsitektur ini berfungsi sebagai inti komputasi untuk mengekstrak, mempelajari hubungan temporal, dan memprediksi karakteristik kepribadian (OCEAN) secara *supervised*.

##### 2.1.4.1 Convolutional Neural Networks (CNN)

Convolutional Neural Network atau CNN merupakan arsitektur *deep learning* yang dirancang untuk memproses data berbentuk grid, seperti citra digital maupun representasi spektral audio. CNN memiliki kemampuan untuk melakukan ekstraksi fitur secara otomatis melalui operasi *convolution*, yaitu proses penerapan filter atau kernel pada data input untuk mendeteksi pola tertentu. Pola tersebut dapat berupa tepi, tekstur, bentuk objek, ekspresi wajah, hingga karakteristik frekuensi suara. Arsitektur CNN umumnya terdiri dari beberapa lapisan utama, yaitu *convolution layer*, *pooling layer*, dan *fully connected layer* (Perumal et al., 2024).

> *[Gambar 6 CNN Pipeline (Perumal et al., 2024)]*

a. **Convolutional Layer** merupakan komponen utama pada CNN yang berfungsi untuk mengekstraksi fitur dari data input melalui operasi *convolution*. Pada lapisan ini, CNN bisa memiliki beberapa lapisan yang dilalui. Lapisan awal CNN umumnya mempelajari fitur dasar seperti garis, tepi, dan tekstur, sedangkan lapisan yang lebih dalam mampu mengenali fitur yang lebih kompleks dan abstrak.  
b. **Pooling Layer** biasanya ditempatkan setelah *convolutional layer* dan berfungsi untuk melakukan *down-sampling* atau pengurangan dimensi data. Proses ini bertujuan untuk mengurangi kompleksitas komputasi, mempercepat proses pelatihan, serta membantu mengurangi risiko *overfitting*. Selain itu, *pooling layer* juga membantu model menjadi lebih tahan terhadap perubahan posisi, distorsi, maupun sudut objek pada citra.  
c. **Fully Connected (FC) Layer** merupakan lapisan yang umumnya berada pada bagian akhir arsitektur CNN. Pada lapisan ini, seluruh neuron saling terhubung dengan neuron pada lapisan sebelumnya sehingga membentuk proses klasifikasi seperti pada jaringan syaraf tiruan konvensional. Data dari *feature map* sebelumnya akan diubah menjadi bentuk vektor (*flattening*) sebelum diproses oleh FC layer. Lapisan ini berfungsi untuk menginterpretasikan fitur-fitur yang telah diekstraksi dan menghasilkan prediksi akhir dari model.  
d. **Activation Function** merupakan komponen penting dalam CNN yang berfungsi untuk menambahkan sifat non-linear pada model. Fungsi aktivasi memungkinkan CNN mempelajari pola dan hubungan kompleks pada data yang tidak dapat direpresentasikan hanya dengan operasi linear. Beberapa fungsi aktivasi yang umum digunakan antara lain Rectified Linear Unit (ReLU), Sigmoid, dan Tanh.  

Dalam penelitian ini, CNN digunakan sebagai dasar arsitektur pada model VGG-Face dan VGGish untuk mengekstraksi fitur visual dan audio dari video wawancara kandidat. Pada VGG-Face, CNN digunakan untuk mempelajari pola visual seperti ekspresi wajah, gerakan mata, dan karakteristik nonverbal lainnya. Sementara itu, pada VGGish, CNN digunakan untuk mempelajari pola akustik dari representasi log Mel-spectrogram, seperti intonasi, energi suara, dan ritme bicara. Hasil ekstraksi fitur dari kedua model tersebut kemudian direpresentasikan dalam bentuk *embedding vector* dan digunakan sebagai input pada model Bi-LSTM untuk analisis temporal dan prediksi kepribadian.

##### 2.1.4.2 Jaringan Saraf Bidirectional LSTM (Bi-LSTM)

Bidirectional LSTM (Bi-LSTM) merupakan arsitektur jaringan saraf tiruan tingkat lanjut yang dikembangkan untuk menyempurnakan kemampuan pemrosesan data sekuensial. Evolusi arsitektur ini berakar dari Recurrent Neural Network (RNN) konvensional yang memiliki mekanisme *hidden state* sebagai "memori" untuk menyimpan informasi dari urutan waktu sebelumnya. Namun, RNN standar memiliki kelemahan kritis berupa *vanishing gradient*, di mana model kesulitan mempertahankan informasi dari urutan data yang sangat panjang (Al-Selwi et al., 2024).

Untuk mengatasi keterbatasan tersebut, diperkenalkan arsitektur Long Short-Term Memory (LSTM). LSTM menyempurnakan RNN dengan memperkenalkan mekanisme *gates* (*input, forget,* dan *output gate*) yang memungkinkan model untuk mengatur informasi mana yang perlu disimpan atau dihapus. Hal ini membuat LSTM mampu mempelajari dependensi jangka panjang secara lebih stabil. Meskipun demikian, LSTM standar umumnya bersifat unikursif (satu arah), di mana model hanya memanfaatkan konteks masa lalu untuk memprediksi kondisi saat ini.

Pada data yang kompleks seperti video wawancara, pemahaman terhadap suatu perilaku sering kali membutuhkan konteks yang muncul baik sebelum maupun setelah perilaku tersebut terjadi. Oleh karena itu, arsitektur Bidirectional Long Short-Term Memory (Bi-LSTM) diterapkan untuk memproses informasi dari dua arah secara simultan, yaitu melalui jalur maju (*forward pass*) dan jalur mundur (*backward pass*). Mekanisme ini memungkinkan model untuk menangkap dependensi temporal jangka panjang, sehingga sangat efektif dalam memahami karakteristik data sekuensial berbasis waktu (*time-series*) seperti data visual dan audio dari rekaman video (Natha et al., 2025).

> *[Gambar 7 Bi-LSTM Architecture (Riza et al., 2024)]*

Mekanisme utama Bi-LSTM melibatkan dua lapisan LSTM paralel:
a. **Lapisan Forward**: Memproses urutan data dari awal hingga akhir guna menangkap konteks masa lalu.  
b. **Lapisan Backward**: Memproses data dari akhir menuju awal guna menangkap konteks masa depan.  

Hasil dari kedua lapisan tersebut kemudian digabungkan untuk menghasilkan representasi fitur yang lebih kaya dan komprehensif (Riza et al., 2024). Kemampuan Bi-LSTM dalam memahami hubungan temporal dua arah sangat penting pada analisis data multimodal seperti video dan audio wawancara. Ekspresi wajah, intonasi suara, maupun pola komunikasi kandidat dapat berubah secara dinamis selama proses wawancara berlangsung. Dengan memanfaatkan konteks dari sebelum dan sesudah suatu kondisi terjadi, Bi-LSTM mampu memahami dinamika perilaku kandidat secara lebih menyeluruh dibandingkan LSTM konvensional.

##### 2.1.4.3 Multimodal Late Fusion

Multimodal Fusion merupakan pendekatan dalam *machine learning* yang menggabungkan informasi dari berbagai modalitas data seperti visual dan audio, untuk memperoleh representasi informasi yang lebih lengkap. Dalam prediksi kepribadian, penggunaan multimodal dinilai penting karena karakteristik perilaku manusia tidak hanya tercermin dari satu jenis komunikasi, tetapi juga melalui kombinasi ekspresi wajah serta pola komunikasi verbal (Zhao et al., 2023).

> *[Gambar 8 Late Fusion scheme (Pereira et al., 2024)]*

Salah satu metode penggabungan multimodal yang umum digunakan adalah *Late Fusion*. Pada pendekatan ini, setiap modalitas diproses secara independen terlebih dahulu menggunakan model masing-masing sebelum hasil representasinya digabungkan pada tahap akhir (*score level*). Dalam penelitian ini, fitur visual hasil ekstraksi VGG-Face dan fitur audio hasil ekstraksi VGGish diproses secara terpisah sebelum digabungkan untuk proses prediksi kepribadian menggunakan Bi-LSTM.

Pendekatan *Late Fusion* dipilih karena memiliki fleksibilitas yang lebih baik dalam menangani perbedaan karakteristik antar modalitas data dibandingkan metode *Early Fusion* (Pereira et al., 2024). Selain itu, metode ini juga memiliki kompleksitas komputasi yang lebih rendah karena proses ekstraksi fitur dilakukan secara independen pada masing-masing modalitas. Dengan demikian, sistem dapat memproses data visual dan audio secara lebih efisien tanpa harus menggabungkan seluruh data mentah pada tahap awal pemodelan.

#### 2.1.5 Analisis Kandidat

Evaluasi keselarasan antara karakteristik individu dengan dinamika lingkungan kerja merupakan faktor krusial dalam menentukan keberhasilan pengelolaan sumber daya manusia. Dalam ranah psikologi industri, tingkat kesesuaian antara kompetensi personal dan tuntutan pekerjaan (Person-Job Fit) terbukti berpengaruh signifikan terhadap peningkatan performa kerja kandidat (Kristof-Brown et al., 2023; Nur Kusaeni, 2023). Sebaliknya, adanya ketidaksesuaian (*mismatch*) pada aspek ini dapat memicu tekanan psikologis yang berpotensi menimbulkan kejenuhan kerja atau *job burnout* (Angelini, 2023). Di sisi lain, performa yang optimal juga harus ditunjang oleh kemampuan komunikasi yang efektif, di mana kandidat mampu memahami konteks dan menyampaikan respons secara relevan selama proses wawancara berlangsung (Pitkävirta, 2024).

Berangkat dari keterkaitan tersebut, penelitian ini memanfaatkan hasil prediksi kepribadian dan analisis respons wawancara untuk menghasilkan indikator analisis Person-Job Fit. Indikator ini tidak diposisikan sebagai variabel prediksi utama, melainkan sebagai fitur turunan (*derived features*) yang dibangun berdasarkan hasil analisis Big Five Personality. Selanjutnya, indikator analisis tersebut diintegrasikan ke dalam sistem AIView untuk memberikan representasi kualitas kandidat secara lebih komprehensif dari segi kecocokan terhadap profil pekerjaan. Dengan demikian, indikator yang dihasilkan berfungsi sebagai informasi pendukung dalam proses pengambilan keputusan rekrutmen dan bukan sebagai alat diagnosis psikologis maupun penentu keputusan secara otomatis.

##### 2.1.5.1 Person-Job Fit Score

Person-Job Fit (P-J Fit) merupakan konsep yang menjelaskan tingkat kesesuaian antara karakteristik kepribadian dan keterampilan dengan tuntutan serta tanggung jawab pekerjaan yang dijalankan (Kristof-Brown et al., 2023). Edwards (1991) menyatakan bahwa P-J Fit tercapai ketika kapasitas individu mampu memenuhi tuntutan pekerjaan, atau sebaliknya, ketika karakteristik pekerjaan mampu memenuhi kebutuhan individu. Tingkat kesesuaian (*congruency*) yang tinggi terbukti berkorelasi positif terhadap performa kerja, kepuasan kerja, komitmen organisasi, serta keberlangsungan karier karyawan.

Penelitian *Personality Profiles of 263 Occupations* (2024) menunjukkan bahwa berbagai jenis pekerjaan memiliki profil Big Five Personality yang berbeda secara konsisten. Penelitian tersebut memetakan 263 jenis pekerjaan berdasarkan rata-rata skor kepribadian para pekerja yang menempati pekerjaan tersebut. Profil tersebut digunakan sebagai basis pengetahuan untuk menghitung tingkat kesesuaian (*Person-Job Fit Score*) antara karakteristik kepribadian kandidat terhadap pekerjaan, untuk menghasilkan rekomendasi posisi pekerjaan yang paling sesuai.

**a. Occupation Personality Profiles**  
Penelitian ini mengukur Person-Job Fit dengan membandingkan profil hasil prediksi model (Big Five Personality) terhadap profil kepribadian pekerjaan yang ada di Tabel 1. Semakin tinggi tingkat kemiripan antara kedua profil tersebut, maka semakin tinggi tingkat kesesuaian individu terhadap pekerjaan yang direkomendasikan. Pendekatan ini memungkinkan sistem untuk memberikan rekomendasi pekerjaan berdasarkan karakteristik kepribadian yang teridentifikasi dari hasil analisis video.

**Tabel 1 Personality Profile Occupations**

| ISCO_4d_name | Neuroticism | Extraversion | Openness | Agreeableness | Conscientiousness |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Armed Forces Occupations | 45,68 | 47,81 | 51,15 | 45,81 | 51,02 |
| Managers | 45,34 | 50,41 | 52,26 | 47,33 | 51,20 |
| Self-employed / Sole Proprietors | 46,11 | 48,64 | 48,53 | 48,09 | 50,50 |
| Unspecified Heads of Department | 47,40 | 51,12 | 51,44 | 48,16 | 51,17 |
| Self-employed / Entrepreneurs | 46,49 | 50,49 | 51,80 | 46,32 | 49,97 |
| Unspecified Board Members | 44,91 | 50,07 | 51,56 | 46,43 | 50,48 |
| Unspecified Team Leaders | 48,19 | 51,29 | 52,26 | 48,56 | 50,47 |

Penelitian *Personality Profiles of 263 Occupations* (2024) memetakan profil Big Five Personality (OCEAN) dari 263 jenis pekerjaan berdasarkan data lebih dari 68.000 individu. Setiap pekerjaan direpresentasikan oleh nilai rata-rata trait Big Five yang telah distandarisasi menggunakan T-score ($M=50$, $SD=10$). Profil tersebut dapat digunakan sebagai representasi karakteristik kepribadian yang umum ditemukan pada suatu pekerjaan.

**b. Konversi Hasil Prediksi Big Five (OCEAN) ke T-Score**  
Pada penelitian ini, model prediksi Big Five Personality menghasilkan skor untuk setiap dimensi kepribadian dalam rentang 0-1. Sementara itu, data *Occupational Personality Profiles* direpresentasikan dalam bentuk T-Score dengan rata-rata (*mean*) 50 dan standar deviasi 10. Agar kedua profil berada pada skala pengukuran yang sama, hasil prediksi Big Five terlebih dahulu dinormalisasi ke dalam bentuk T-Score sebelum dilakukan perhitungan tingkat kesesuaian.

Tahap pertama adalah menghitung Z-Score, yang digunakan untuk menunjukkan posisi suatu nilai terhadap rata-rata populasi dalam satuan standar deviasi. Perhitungan Z-Score dilakukan menggunakan Persamaan berikut:

$$Z_{i} = \frac{X_{i} - \mu}{\sigma} \quad (1)$$

Keterangan:
* $Z_{i}$ = nilai Z-Score pada dimensi kepribadian ke-$i$
* $X_{i}$ = skor prediksi Big Five hasil model
* $\mu$ = rata-rata populasi pada dimensi kepribadian yang bersesuaian
* $\sigma$ = standar deviasi populasi pada dimensi kepribadian yang bersesuaian

Setelah nilai Z-Score diperoleh, dilakukan normalisasi ke dalam bentuk T-Score menggunakan transformasi linear standar psikometri dengan nilai rata-rata 50 dan standar deviasi 10 (Anni et al., 2024).

$$T_{i} = (Z_{i} \times 10) + 50 \quad (2)$$

Keterangan:
* $T_{i}$ = nilai T-Score pada dimensi kepribadian ke-$i$
* $Z_{i}$ = nilai Z-Score pada dimensi kepribadian ke-$i$

Hasil normalisasi ini menghasilkan profil kepribadian individu dalam skala yang sama dengan *Occupational Personality Profiles* sehingga dapat digunakan untuk proses pengukuran kesesuaian pekerjaan.

**c. Similarity antara hasil prediksi terhadap Personality Occupation Profile**  
Setelah proses normalisasi, profil kepribadian individu dan profil pekerjaan direpresentasikan sebagai vektor:

$$P = [N, E, O, A, C]$$
$$J = [N, E, O, A, C] \quad (3)$$

Dimana:
* $P$ = Profil prediksi Big Traits Personality
* $J$ = Profil Personality Occupation

Selanjutnya, tingkat kesesuaian dihitung menggunakan metode *Cosine Similarity* yang mengukur kedekatan antara dua vektor kepribadian:

$$\text{Similarity}(P, J) = \frac{\sum_{i=1}^{n} P_{i} J_{i}}{\sqrt{\sum_{i=1}^{n} P_{i}^{2}} \sqrt{\sum_{i=1}^{n} J_{i}^{2}}} \quad (4)$$

Nilai *similarity* yang semakin mendekati 1 menunjukkan tingkat kesesuaian yang semakin tinggi antara profil kepribadian individu dengan profil kepribadian pekerjaan. Seluruh pekerjaan kemudian diurutkan berdasarkan top-$N$ ($N=3$) nilai *similarity* untuk menghasilkan rekomendasi pekerjaan dengan tingkat kesesuaian tertinggi. Nilai $N=3$ dipilih untuk memberikan alternatif pilihan kepada pengguna namun tetap dalam jumlah pilihan yang terbatas.

#### 2.1.6 Evaluasi

Berdasarkan dataset ChaLearn yang memiliki label kontinu (rentang 0 hingga 1), metrik evaluasi yang digunakan adalah:

**a. Mean Absolute Error (MAE):**  
Mengukur rata-rata selisih absolut antara nilai kepribadian prediksi model dengan nilai asli (*ground truth*).

$$MAE = \frac{1}{n} \sum_{i=1}^{n} |y_{i} - \hat{y}_{i}| \quad (5)$$

Keterangan:
* $n$ = jumlah data
* $y_{i}$ = nilai aktual
* $\hat{y}_{i}$ = nilai prediksi
* $|y_{i} - \hat{y}_{i}|$ = selisih absolut antara nilai aktual dan prediksi

**b. Root Mean Squared Error (RMSE):**  
RMSE digunakan untuk mengukur besarnya rata-rata kesalahan prediksi model terhadap nilai aktual. RMSE dirumuskan sebagai:

$$RMSE = \sqrt{\frac{1}{n} \sum_{i=1}^{n} (y_{i} - \hat{y}_{i})^{2}} \quad (6)$$

Keterangan:
* $RMSE$ = Root Mean Squared Error
* $n$ = jumlah sampel
* $y_{i}$ = nilai aktual (*ground truth*)
* $\hat{y}_{i}$ = nilai hasil prediksi model

**c. Coefficient of Determination ($R^{2}$ Score):**  
Coefficient of Determination atau skor $R^{2}$ merupakan metrik evaluasi statistik yang digunakan untuk mengukur sejauh mana variabilitas dari nilai target asli (*ground truth*) Big Five Personality dapat dijelaskan secara linier oleh fitur-fitur multimodal (fitur visual VGG-Face dan fitur audio VGGish) melalui model sekuensial Bi-LSTM yang dibangun. Skor $R^{2}$ memberikan indikasi mengenai kualitas dan kekuatan kecocokan (*goodness of fit*) dari model regresi secara keseluruhan.

Persamaan $R^{2}$:

$$R^{2} = 1 - \frac{SS_{res}}{SS_{tot}} \quad (7)$$

Keterangan:
* $R^{2}$ = koefisien determinasi
* $SS_{res}$ = Sum of Squares of Residuals (jumlah kuadrat error), dimana $SS_{res} = \sum (y_{i} - \hat{y}_{i})^{2}$
* $SS_{tot}$ = Total Sum of Squares (total variasi data), dimana $SS_{tot} = \sum (y_{i} - \overline{y})^{2}$

---

### 2.2 Tinjauan Pustaka

Tinjauan pustaka dilakukan untuk melakukan kajian mendalam terhadap penelitian-penelitian terdahulu yang relevan dengan topik analisis kepribadian otomatis dan pemrosesan data multimodal. Kajian ini menjadi acuan dan pijakan ilmiah dalam menentukan arah serta kebaruan (*novelty*) dari penelitian ini.

1. **Aslan & Güdükbay, 2019** — *Multimodal Video-based Apparent Personality Recognition Using Long Short-Term Memory and Convolutional Neural Networks*  
   Penelitian yang dilakukan berfokus pada sistem *multimodal apparent personality recognition* menggunakan modalitas wajah, *ambient*, audio, dan transkripsi teks. Metode menggunakan ResNet, VGGish, ELMo embedding, dan LSTM untuk memahami hubungan spasial dan temporal dari perilaku kandidat. Seluruh fitur digabungkan menggunakan *feature-level fusion*. Pengujian pada ChaLearn First Impressions V2 menghasilkan *mean accuracy* sekitar 0,91–0,92. (Aslan & Güdükbay, 2019)

2. **Sreevidya & Samiappan, 2022** — *Intermediate layer attention mechanism for multimodal fusion in personality and affect computing*  
   Penelitian ini berfokus pada pengembangan arsitektur multimodal untuk *personality and affect computing* menggunakan audio, visual, dan teks. Metode memanfaatkan OpenSMILE untuk audio, MTCNN dan OpenFace untuk visual, serta Sentence-RoBERTa untuk teks. Proses *fusion* dilakukan menggunakan *inter-modal* dan *intra-modal attention*. Hasil penelitian menunjukkan performa kompetitif dengan akurasi mencapai 96%. (Sreevidya & Samiappan, 2022)

3. **Escalante et al., 2022** — *Modeling, Recognizing, and Explaining Apparent Personality from Videos*  
   Penelitian yang dilakukan membahas *explainability* dan *interpretability* pada sistem *apparent personality recognition* berbasis video. Penelitian menggunakan pendekatan multimodal berbasis video, audio, dan transkripsi verbal dari dataset ChaLearn First Impression. Selain melakukan prediksi Big Five Personality Traits, penelitian juga mengevaluasi kemampuan model dalam memberikan penjelasan terhadap hasil prediksi. Hasil penelitian menunjukkan bahwa sistem multimodal mampu menghasilkan performa prediksi tinggi, namun masih terdapat potensi bias dan subjektivitas pada proses anotasi dan pengambilan keputusan model. (Escalante et al., 2022)

4. **Mawalim et al., 2023** — *Personality trait estimation in group discussions using multimodal analysis and speaker embedding*  
   Penelitian yang dilakukan berfokus pada estimasi otomatis Big Five Personality Traits dalam diskusi kelompok menggunakan analisis multimodal dan *speaker embedding*. Modalitas yang digunakan meliputi audio, visual, bahasa, dan perilaku komunikasi. Penelitian memanfaatkan *i-vector* dan *x-vector* untuk menangkap karakteristik identitas suara. Hasil penelitian menunjukkan bahwa integrasi multimodal meningkatkan performa prediksi dengan peningkatan rata-rata F1-score sekitar 8%. (Mawalim et al., 2023)

5. **Zhao et al., 2023** — *Integrating audio and visual modalities for multimodal personality trait recognition via hybrid deep learning*  
   Penelitian berfokus pada pengembangan sistem *multimodal personality recognition* berbasis audio dan visual menggunakan CNN, Bi-LSTM, dan Transformer. Visual diproses menggunakan VGG-Face, sedangkan audio menggunakan VGGish. Fitur temporal dimodelkan menggunakan Bi-LSTM dan Transformer sebelum digabungkan melalui *decision-level fusion* berbasis regresi linear. Pengujian pada ChaLearn First Impression V2 menunjukkan performa lebih baik dibanding pendekatan unimodal. (Zhao et al., 2023)

6. **Jualou Wang et al., 2024** — *A single modality apparent first impression personality recognition model with temporal emotion based LSTM*  
   Penelitian yang dilakukan berfokus pada prediksi *apparent first impression* terhadap dimensi Big Five Personality Traits menggunakan pendekatan *single-source visual* berbasis informasi wajah. Metode yang digunakan memanfaatkan arsitektur VGG-Face dan CNN untuk mengekstraksi fitur spasial dan temporal wajah dari video wawancara. Sistem memproses ekspresi emosi secara *frame-by-frame* untuk memahami perilaku kandidat selama wawancara. Pengujian dilakukan menggunakan dataset ChaLearn dan menghasilkan akurasi sebesar 90,67%, terutama pada dimensi Extraversion. (Jualou Wang et al., 2024)

7. **Bounab et al., 2024** — *Towards job screening and personality traits estimation from video transcriptions*  
   Penelitian berfokus pada prediksi Big Five Personality Traits dan *job interview score* menggunakan pendekatan Natural Language Processing (NLP) berbasis transkripsi wawancara. Penelitian menggunakan *preprocessing text*, *embedding* seperti Word2Vec, GloVe, FastText, dan TF-IDF, serta arsitektur Bi-LSTM dengan *attention mechanism*. Evaluasi menggunakan dataset ChaLearn LAP 2016 menunjukkan akurasi sebesar 89,27% untuk prediksi kepribadian dan 89,16% untuk penilaian wawancara. (Bounab et al., 2024)

8. **Koutsoumpis et al., 2024** — *Beyond traditional interviews: Psychometric analysis of asynchronous video interviews for personality and interview performance evaluation using machine learning*  
   Penelitian ini membahas analisis psikometrik *asynchronous video interviews* (AVI) menggunakan *machine learning* untuk memprediksi kepribadian dan performa wawancara. Data yang digunakan mencakup audio, visual, dan transkripsi dari 710 partisipan. Metode menggunakan *two-level regression framework* dengan *neural network* dan Bayes Ridge Regression. Hasil penelitian menunjukkan nilai $R^{2}$ sebesar 0,44 pada prediksi performa wawancara dan 0,39 pada prediksi Extraversion. (Koutsoumpis et al., 2024)

9. **Sui & Ma, 2025** — *Personality Traits Assessment Through Social Media Likes: A Trimodal Learning Approach Integrating Correlated Video, Audio, and Text*  
   Penelitian berfokus pada prediksi Big Five Personality Traits menggunakan pendekatan *trimodal learning* berbasis video, audio, dan teks dari media sosial. Modalitas visual diproses menggunakan 3D-CNN dan *temporal-spatial attention*, audio menggunakan VGG-VD19 berbasis *log-mel spectrogram*, sedangkan teks menggunakan kombinasi Transformer dan Bi-LSTM. Seluruh fitur digabungkan menggunakan *weighted fusion* dan menghasilkan akurasi sebesar 85,2% dengan Macro-F1 sebesar 84,6%. (Sui & Ma, 2025)

10. **Sarikaya & KüçükmaniSa, 2026** — *TB5I: A Multimodal Turkish Interview Dataset and AI-Based Big Five Personality Trait Prediction*  
    Penelitian ini mengembangkan TB5I, yaitu dataset wawancara multimodal pertama berbahasa Turki yang dianotasi menggunakan skor Big Five Personality Traits. Dataset mencakup video, audio, transkripsi, dan atribut sosiodemografi. Penelitian membandingkan metode regresi tradisional dengan model berbasis BERT menggunakan representasi TF-IDF dan *contextual embedding*. Hasil evaluasi menunjukkan model BERT memperoleh performa terbaik dengan RMSE sebesar 2,67. (Sarikaya & KüçükmaniSa, 2026)

#### 2.2.1 Research Gap

Berdasarkan kajian mendalam terhadap berbagai penelitian terdahulu di bidang prediksi kepribadian otomatis (*automated personality prediction*), ditemukan beberapa kesenjangan nyata (*research gaps*) antara kapabilitas sistem yang sudah ada dengan kebutuhan nyata di industri rekrutmen saat ini. Analisis kesenjangan tersebut dijabarkan pada Tabel 2 berikut:

**Tabel 2 Research Gap**

| No | Penulis & Tahun | Judul Penelitian | Fokus Penelitian | Research Gap |
| :--- | :--- | :--- | :--- | :--- |
| 1) | (Aslan & Güdükbay, 2019) | *Multimodal Video-based Apparent Personality Recognition Using Long Short-Term Memory and Convolutional Neural Networks* | Pengembangan sistem *multimodal apparent personality recognition* berbasis video dengan integrasi modalitas wajah, audio, *ambient*, dan transkripsi teks menggunakan CNN, VGGish, ResNet, ELMo embedding, dan LSTM untuk memahami perilaku kandidat. | Menggunakan *early/feature-level fusion* yang rentan terhadap fenomena *imbalance modality* (satu fitur mendominasi fitur lain). AIView menawarkan penggunaan *late-fusion* untuk mengatasi ketidakseimbangan tersebut. |
| 2) | (Sreevidya & Samiappan, 2022) | *Intermediate layer attention mechanism for multimodal fusion in personality and affect computing* | Pengembangan multimodal *personality and affect computing* menggunakan audio, visual, dan teks dengan mekanisme *inter-modal* dan *intra-modal attention* untuk tugas prediksi kepribadian, emosi, dan analisis sentimen. | Menggunakan arsitektur multimodal yang kompleks. AIView menawarkan pendekatan yang lebih sederhana. |
| 3) | (Escalante et al., 2022) | *Modeling, Recognizing, and Explaining Apparent Personality from Videos* | Pengembangan dan evaluasi sistem *apparent personality recognition* berbasis video dengan fokus pada *explainability* dan *interpretability* model multimodal dalam memprediksi Big Five Personality Traits dan *job interview score*. | Terdapat risiko bias tinggi pada model multimodal karena anotasi teks/audio yang subjektif. AIView meminimalisir bias bahas/verbal dengan mengandalkan data fitur wajah yang lebih konsisten. |
| 4) | (Mawalim et al., 2023) | *Personality trait estimation in group discussions using multimodal analysis and speaker embedding* | Estimasi otomatis Big Five Personality Traits dalam diskusi kelompok menggunakan pendekatan multimodal dan *speaker embedding* untuk menganalisis karakteristik suara, komunikasi, dan interaksi sosial. | Berfokus pada dinamika interaksi kelompok dan *speaker embedding* (identitas suara). AIView berfokus pada skenario spesifik *1-on-1* sehingga minim gangguan distraksi visual dari peserta lain. |
| 5) | (Zhao et al., 2023) | *Integrating audio and visual modalities for multimodal personality trait recognition via hybrid deep learning* | Pengembangan sistem *multimodal personality trait recognition* berbasis integrasi audio dan visual menggunakan *hybrid deep learning* yang mengombinasikan CNN, Bi-LSTM, dan Transformer untuk menangkap hubungan spasial dan temporal perilaku kandidat. | Kombinasi Bi-LSTM dan Transformer untuk audio-visual membutuhkan *resource* GPU tinggi. AIView mengoptimalkan performa khusus pada jalur visual dengan memaksimalkan arsitektur Bi-LSTM dan *late-fusion*. |
| 6) | (Jualou Wang et al., 2024) | *A single modality apparent first impression personality recognition model with temporal emotion based LSTM* | Prediksi *apparent first impression* terhadap dimensi Big Five Personality Traits menggunakan pendekatan *single-source visual* berbasis wajah dengan ekstraksi fitur spasial dan temporal dari ekspresi wajah kandidat selama wawancara. | Hanya menggunakan modalitas visual sehingga informasi paralinguistik dari suara kandidat belum dimanfaatkan. AIView mengintegrasikan fitur wajah (VGG-Face) dan suara (VGGish) untuk memperoleh representasi kepribadian yang lebih komprehensif. |
| 7) | (Bounab et al., 2024) | *Towards job screening and personality traits estimation from video transcriptions* | Prediksi Big Five Personality Traits dan *job interview score* menggunakan pendekatan Natural Language Processing (NLP) berbasis transkripsi wawancara dengan arsitektur Bi-LSTM dan *attention mechanism* untuk memahami konteks linguistik jawaban kandidat. | Berfokus penuh pada teks (NLP) sehingga mengabaikan isyarat non-verbal (bahasa tubuh & ekspresi mikro wajah). AIView memanfaatkan bahasa non-verbal tersebut sehingga menghasilkan analisis lebih komprehensif dan objektif. |
| 8) | (Koutsoumpis et al., 2024) | *Beyond traditional interviews: Psychometric analysis of asynchronous video interviews for personality and interview performance evaluation using machine learning* | Analisis psikometrik *asynchronous video interview* menggunakan *machine learning* untuk memprediksi Extraversion, Conscientiousness, dan performa wawancara berdasarkan fitur audio, visual, dan linguistik kandidat. | Nilai prediksi psikometrik untuk mendeteksi kepribadian via AVI masih relatif rendah. AIView mencoba meningkatkan sensitivitas deteksi visual dengan eksplorasi fitur spasial VGG-Face kombinasi dengan pemodelan temporal Bi-LSTM. |
| 9) | (Sui & Ma, 2025) | *Personality Traits Assessment Through Social Media Likes: A Trimodal Learning Approach Integrating Correlated Video, Audio, and Text* | Prediksi Big Five Personality Traits menggunakan pendekatan *trimodal learning* yang mengintegrasikan data video, audio, dan teks dari aktivitas media sosial melalui kombinasi 3D-CNN, Transformer, Bi-LSTM, dan *multimodal fusion*. | Arsitektur trimodal sangat berat secara komputasi (3D-CNN & Transformer). AIView memangkas kompleksitas komputasi yang rumit namun tetap akurat dengan Bi-LSTM. |
| 10) | (Sarikaya & KüçükmaniSa, 2026) | *TB5I: A Multimodal Turkish Interview Dataset and AI-Based Big Five Personality Trait Prediction* | Pengembangan dataset TB5I sebagai wawancara multimodal berbahasa Turki yang dianotasi menggunakan skor Big Five Personality Traits serta evaluasi model regresi tradisional dan BERT untuk prediksi kepribadian berbasis transkripsi wawancara. | Sangat bergantung pada kompleksitas modalitas teks (*contextual embedding*). AIView mengurangi ketergantungan terhadap bahasa dengan memanfaatkan fitur wajah dan suara yang lebih universal. |

Berdasarkan kajian analisis *gap* dari penelitian sebelumnya, AIView dikembangkan menggunakan pendekatan multimodal yang mengintegrasikan fitur visual wajah serta karakteristik audio. Pendekatan ini bertujuan untuk menghasilkan evaluasi kepribadian individu yang lebih komprehensif, kontekstual, dan relevan, khususnya dalam mendukung analisis kepribadian terhadap kesesuaian pekerjaan.

---

## BAB 3. METODOLOGI PENELITIAN

### 3.1 Tempat dan Waktu Pelaksanaan

Penelitian ini dilaksanakan di laboratorium Teknologi Informasi Sistem Komputer dan Kontrol (SKK) Politeknik Negeri Jember dengan fokus utama pada pengembangan dan pengujian *Artificial Intelligence Engine* (AI Engine) pada sistem AIView. Laboratorium tersebut digunakan sebagai lingkungan penelitian karena memiliki fasilitas pendukung untuk pengembangan sistem berbasis *deep learning*, khususnya dalam pemrosesan data multimodal berupa video dan audio. Penelitian ini dilaksanakan selama 12 bulan, dimulai dari bulan Maret 2026 hingga bulan Februari 2027.

**Tabel 3 Timeline Penelitian**

| No | Tahapan Penelitian | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | Business Understanding | | | | | | | | | | | | |
| 2 | Data Understanding | | | | | | | | | | | | |
| 3 | Data Preparation | | | | | | | | | | | | |
| 4 | Modeling (Visual) | | | | | | | | | | | | |
| 5 | Modeling (Audio) | | | | | | | | | | | | |
| 6 | Evaluation | | | | | | | | | | | | |
| 7 | Deployment | | | | | | | | | | | | |
| 8 | Pembuatan Laporan | | | | | | | | | | | | |

---

### 3.2 Bahan dan Alat

Dalam pelaksanaan penelitian ini, diperlukan kesiapan bahan dan alat yang terstandarisasi untuk mendukung seluruh tahapan komputasi yang berat. Komponen bahan dalam penelitian ini difokuskan pada ketersediaan data sekunder yang valid sebagai *ground truth*. Sementara itu, komponen alat mencakup spesifikasi perangkat keras (*hardware*) berkinerja tinggi untuk kebutuhan akselerasi pemrosesan *deep learning* serta perangkat lunak (*software*) yang berperan dalam pengembangan arsitektur *pipeline* AI dan antarmuka aplikasi.

#### 3.2.1 Bahan

Bahan yang digunakan dalam penelitian ini terdiri dari dataset, *pre-trained model*, serta berbagai pustaka (*library*) pendukung yang digunakan dalam proses pengembangan sistem AIView.

**a. Dataset ChaLearn First Impressions-V2**  
Penelitian ini menggunakan dataset ChaLearn First Impressions-V2, yang merupakan salah satu dataset paling standar dan luas digunakan dalam riset pengenalan kepribadian otomatis (*Automatic Personality Recognition*). Dataset ini dirancang khusus untuk mengevaluasi bagaimana mesin dapat memprediksi kesan pertama (*first impressions*) manusia terhadap kepribadian orang lain melalui data multimodal. Anotasi atau pemberian label pada dataset ini dilakukan melalui proses yang sangat ketat untuk memastikan objektivitas nilai *ground truth*, di mana label untuk setiap video didasarkan pada lima dimensi Big Five Personality (OCEAN). Karakteristik utama dari dataset ini dijelaskan pada Tabel 4.

**b. Pre-trained Models:**
1. **VGG-Face**: untuk ekstraksi fitur visual wajah dari *frame* video wawancara. Pada penelitian ini, *embedding* visual yang digunakan berasal dari lapisan Fully Connected 7 (FC7) dengan dimensi fitur sebesar 4096.
2. **VGGish**: untuk ekstraksi fitur audio berupa *embedding* berdimensi 128 dari sinyal suara wawancara kandidat.

**c. Library Utama (Python Ecosystem)**  
Berbagai pustaka Python digunakan untuk mendukung proses pengembangan dan implementasi sistem, antara lain:
1. **TensorFlow dan Keras**: Framework utama untuk membangun arsitektur model Late Fusion Bi-LSTM.
2. **OpenCV**: untuk proses *preprocessing* video, ekstraksi *frame*, manipulasi citra, dan perubahan ukuran (*resizing*) *frame* video.
3. **NumPy & Pandas**: untuk manipulasi matriks fitur (`.npy`), pengolahan label data, serta manajemen dataset penelitian.
4. **PyTorch**: untuk mendukung proses komputasi *deep learning* dan implementasi beberapa model ekstraksi fitur.
5. **TorchVGGish**: sebagai implementasi VGGish berbasis PyTorch untuk proses ekstraksi *embedding* audio.

#### 3.2.2 Perangkat Lunak (Software)

Perangkat lunak yang digunakan dalam penelitian ini mencakup lingkungan pengembangan (*development environment*), pustaka pemrosesan data, serta model kecerdasan buatan berbasis *pre-trained* untuk mendukung kebutuhan arsitektur multimodal. Daftar perangkat lunak tersebut adalah sebagai berikut:
a. Windows 11  
b. Python versi 3.12  
c. WSL 2 (Windows Subsystem for Linux)  
d. Visual Studio Code (VS Code)  
e. JupyterLab  
f. Driver & Toolkit: NVIDIA CUDA Toolkit dan cuDNN.  

#### 3.2.3 Perangkat Keras (Hardware)

Perangkat keras yang digunakan dalam penelitian ini berfungsi untuk mendukung seluruh tahapan, mulai dari pemrosesan awal data video (*preprocessing*), ekstraksi fitur multimodal, pelatihan (*training*), hingga inferensi model cerdas secara paralel. Spesifikasi perangkat keras yang digunakan adalah sebagai berikut:
a. **Processor**: Intel Core i5 14450HX 14th gen  
b. **GPU**: NVIDIA RTX 4050 6GB VRAM (Laptop GPU)  
c. **RAM**: 16GB DDR5 5600Mhz  
d. **Storage**: SSD NVME 512GB  

---

### 3.3 Metode Penelitian

Penelitian ini menggunakan metode eksperimental dengan pendekatan kuantitatif serta menerapkan kerangka kerja *Cross-Industry Standard Process for Data Mining* (CRISP-DM) untuk pengembangan sistem. Metode eksperimental digunakan untuk mengembangkan, menguji, dan mengevaluasi model prediksi kepribadian yang dibangun berdasarkan data multimodal berupa visual dan audio. Pemilihan CRISP-DM didasarkan pada kemampuannya dalam menyediakan tahapan pengembangan yang sistematis dan terstruktur, sehingga proses pengembangan model dapat dilakukan secara terarah mulai dari identifikasi permasalahan hingga implementasi sistem.

*Cross Industry Standard Process for Data Mining* (CRISP-DM) merupakan salah satu metodologi yang paling banyak digunakan dalam pengembangan proyek *data mining* dan *machine learning* (Kannengiesser & Gero, 2023). Metodologi ini diperkenalkan pada tahun 1996 oleh konsorsium yang terdiri dari Daimler-Benz, SPSS, dan NCR sebagai standar proses yang dapat diterapkan pada berbagai bidang industri (Shimaoka et al., 2024). CRISP-DM menyediakan kerangka kerja yang sistematis dan terstruktur dalam mengubah data menjadi informasi yang bermanfaat untuk mendukung pengambilan keputusan.

> *[Gambar 9 CRISP-DM Phases (Shimaoka et al., 2024)]*

Tahapan CRISP-DM yang digunakan terdiri dari enam fase, yaitu *Business Understanding*, *Data Understanding*, *Data Preparation*, *Modeling*, *Evaluation*, dan *Deployment*.

#### 3.3.1 Business Understanding

Berfokus pada pemahaman permasalahan, kebutuhan, dan tujuan yang ingin dicapai. Pada tahap ini dilakukan identifikasi permasalahan penelitian, penentuan tujuan sistem, serta perumusan kebutuhan yang harus dipenuhi. Hasil dari tahap ini digunakan sebagai dasar dalam menentukan pendekatan analisis data dan metode yang akan digunakan pada penelitian.

#### 3.3.2 Data Understanding

Pada tahap ini dilakukan pemahaman terhadap karakteristik dataset yang digunakan. Dataset yang digunakan adalah ChaLearn First Impression V2 yang berisi rekaman video wawancara kandidat beserta label Big Five Personality. Dataset terdiri dari 10.000 video dengan durasi sekitar 15 detik pada setiap video. Masing-masing video memiliki lima nilai label kepribadian, yaitu Openness, Conscientiousness, Extraversion, Agreeableness, dan Neuroticism dengan rentang nilai antara 0 hingga 1.

**Tabel 4 Karakteristik Dataset Chalearn First Impression V2**

| Komponen | Deskripsi |
| :--- | :--- |
| Video | Rekaman vlog atau AVI |
| Durasi | ±15 detik |
| Format | `.mp4` |
| Label | Big Five Personality |
| Rentang Nilai Label (OCEAN) | 0–1 |

#### 3.3.3 Data Preparation

Tahap *data preparation* bertujuan untuk mempersiapkan data agar dapat digunakan pada proses pembangunan model. Pada tahap ini dilakukan serangkaian proses untuk meningkatkan kualitas data dan menyesuaikan format data dengan kebutuhan model yang digunakan. Proses yang dilakukan meliputi pembersihan data, ekstraksi fitur, transformasi data, normalisasi, serta pembagian dataset. Fase ini mengintegrasikan dua alur persiapan data (*dual-stream data preparation*) yang dirancang khusus untuk menangani karakteristik unik dari masing-masing modalitas.

**a. Visual Stream Preparation**  
Alur ini berfokus pada transformasi berkas video mentah (format `.mp4`) menjadi rangkaian data spasial yang siap diolah oleh model *deep learning*. Proses ini diawali dengan ekstraksi *frame*, di mana berkas video dieksplorasi secara periodik melalui metode *uniform sampling* untuk menghasilkan 30 *frame* statis dengan interval waktu yang konstan. Selanjutnya, dilakukan tahapan *face detection* dan *alignment* menggunakan library OpenCV untuk melokalisasi koordinat posisi wajah kandidat. Gambar yang berhasil dideteksi kemudian melewati tahap *cropping* dan *resizing* untuk mengeliminasi area latar belakang yang tidak relevan serta mengubah dimensinya secara seragam menjadi $224 \times 224$ piksel. Setelah tahapan tersebut selesai, proses dilanjutkan dengan *feature extraction* menggunakan arsitektur *pretrained model* VGG-Face untuk mentransformasikan data citra tersebut menjadi vektor karakteristik wajah berdimensi $30 \times 4096$.

> *[Gambar 10 Visual Preparation]*

**b. Audio Stream Preparation**  
Alur ini berfokus pada transformasi sinyal akustik mentah menjadi representasi fitur temporal yang siap diolah oleh Bi-LSTM. Proses ini diawali dengan *audio demultiplexing*, di mana komponen gelombang suara dipisahkan secara utuh dari berkas video utama. Mengingat arsitektur model VGGish membutuhkan masukan sinyal suara dengan durasi yang spesifik, rekaman audio yang telah terpisah kemudian melewati tahapan *audio segmentation* untuk dipotong secara berkala menjadi beberapa segmen kecil masing-masing sepanjang 0,96 detik. Setiap segmen audio tersebut selanjutnya dikonversi menjadi bentuk log-mel spektrogram sebelum diumpankan ke dalam model *pre-trained* VGGish. Proses akhir dilanjutkan dengan *feature extraction* menggunakan arsitektur VGGish untuk menghasilkan matriks fitur tertanam (*feature embedding*) berdimensi 128.

> *[Gambar 11 Audio Preparation]*

#### 3.3.4 Modeling

Tahap *Modeling* merupakan proses pembangunan model untuk memprediksi Big Five Personality berdasarkan fitur visual dan audio yang telah diperoleh pada tahap *data preparation*. Fokus utama terletak pada alur pemrosesan multimodal dan pemodelan temporal berbasis Bidirectional Long Short-Term Memory (Bi-LSTM), yang diakhiri dengan proses integrasi *Late-Fusion*. Perancangan arsitektur ini bertujuan untuk membangun model prediksi Big Five Personality Traits berbasis multimodal yang mampu memanfaatkan informasi visual dan audio secara bersamaan.

**a. Visual Modeling**  
Fitur visual yang diperoleh dari model VGG-Face berupa vektor berdimensi $30 \times 4096$ digunakan sebagai masukan pada model Bi-LSTM. Model ini bertujuan untuk mempelajari pola temporal dari karakteristik visual kandidat dan menghasilkan prediksi lima dimensi Big Five Personality, yaitu Openness, Conscientiousness, Extraversion, Agreeableness, dan Neuroticism.

> *[Gambar 12 Visual Modeling]*

**b. Audio Modeling**  
Fitur audio yang diperoleh dari model VGGish berupa representasi *feature embedding* ($15 \times 128$ vector) digunakan sebagai masukan pada model Bi-LSTM. Model ini bertujuan untuk mempelajari pola temporal dari karakteristik suara kandidat dan menghasilkan prediksi lima dimensi Big Five Personality, yaitu Openness, Conscientiousness, Extraversion, Agreeableness, dan Neuroticism.

> *[Gambar 13 Audio Modeling]*

Karena model visual dan model audio masing-masing menghasilkan prediksi lima dimensi Big Five Personality (OCEAN), diperlukan proses penggabungan hasil prediksi dari kedua modalitas tersebut. Pada tahap ini digunakan metode *late fusion* untuk mengintegrasikan hasil prediksi visual dan audio sehingga diperoleh satu keluaran prediksi Big Five Personality yang lebih representatif.

#### 3.3.5 Evaluation

Tahap *Evaluation* bertujuan untuk mengukur performa model yang telah dibangun serta memastikan bahwa model mampu melakukan prediksi Big Five Personality dengan baik. Evaluasi dilakukan dengan membandingkan hasil prediksi model terhadap nilai aktual pada dataset pengujian.

Pada penelitian ini, evaluasi dilakukan terhadap tiga skenario model, yaitu model berbasis visual, model berbasis audio, dan model multimodal yang menggabungkan kedua modalitas menggunakan metode *late fusion*. Perbandingan ketiga skenario tersebut bertujuan untuk mengetahui kontribusi masing-masing modalitas terhadap performa prediksi serta mengevaluasi efektivitas pendekatan multimodal yang diusulkan.

**a. Evaluasi Modalitas Visual**  
Evaluasi pertama dilakukan pada model yang hanya menggunakan fitur visual hasil ekstraksi VGG-Face sebagai masukan. Model ini digunakan untuk mengetahui kemampuan informasi visual dalam memprediksi lima dimensi Big Five Personality.

**b. Evaluasi Modalitas Audio**  
Evaluasi kedua dilakukan pada model yang hanya menggunakan fitur audio hasil ekstraksi VGGish. Tujuan evaluasi ini adalah mengukur kemampuan karakteristik suara dalam memprediksi kepribadian kandidat. Output kemudian dibandingkan dengan nilai aktual pada dataset pengujian.

**c. Evaluasi Multimodal Visual + Audio**  
Evaluasi ketiga dilakukan pada model multimodal yang menggabungkan hasil prediksi dari modalitas visual dan audio menggunakan metode *late-fusion*. Evaluasi ini bertujuan untuk mengetahui apakah kombinasi kedua modalitas mampu menghasilkan performa yang lebih baik dibandingkan penggunaan modalitas tunggal. Hasil evaluasi model multimodal kemudian dibandingkan dengan hasil evaluasi model visual dan model audio untuk menentukan pendekatan yang memberikan performa terbaik.

Evaluasi dilakukan dengan mengukur performa model menggunakan metrik Mean Absolute Error (MAE), Root Mean Squared Error (RMSE), dan Coefficient of Determination ($R^{2}$). Selanjutnya, hasil evaluasi dari ketiga skenario model, yaitu modalitas visual, modalitas audio, dan kombinasi visual-audio, dibandingkan untuk menganalisis kontribusi masing-masing modalitas terhadap performa prediksi kepribadian. Model dengan nilai MAE dan MSE yang lebih rendah, serta nilai $R^{2}$ dan PCC yang lebih tinggi, dianggap memiliki performa yang lebih baik.

#### 3.3.6 Deployment

Fase akhir dari metodologi CRISP-DM adalah mengimplementasikan model multimodal ke dalam lingkungan produksi berupa aplikasi berbasis web yang diberi nama **AIView**. Tahap ini bertujuan agar sistem dapat diakses secara dinamis oleh pengguna akhir (*end-user*) untuk melakukan analisis kepribadian secara otomatis berdasarkan rekaman video wawancara.

AIView dirancang bagi pengguna untuk menghasilkan prediksi Big Five Personality beserta rekomendasi top-$N$ pekerjaan yang sesuai dengan kepribadian tersebut. Sistem AIView terdiri dari tiga komponen utama, yaitu *Frontend*, *Backend*, dan model prediksi AIView. Secara garis besar, alur kerja (*workflow*) dari aplikasi ini adalah sebagai berikut:

> *[Gambar 14 Pipeline Website AIView]*

**a. Input Pengguna (User Video Upload)**  
Pengguna mengunggah berkas rekaman video (format `.mp4`) melalui antarmuka halaman web yang telah disediakan.

**b. Pemrosesan Sisi Belakang (Backend Processing)**  
Setelah berkas video berhasil diunggah, server *backend* menerima permintaan dan menempatkannya ke dalam sistem antrean (*queue*) untuk diproses secara asinkron. Mekanisme ini memungkinkan beberapa video diproses secara teratur oleh *worker* tanpa mengganggu permintaan pengguna lainnya. Setelah video dipanggil dari antrean, sistem menjalankan tahapan *preprocessing*, ekstraksi fitur, prediksi multimodal, dan penggabungan hasil prediksi hingga menghasilkan keluaran akhir:
1. **Preprocessing Audio dan Visual (Paralel)**: Secara bersamaan, sistem memisahkan saluran audio dan visual dari video utama. Pada jalur visual, dilakukan ekstraksi *frame*, *face detection*, dan *resizing* menjadi $224 \times 224$ piksel. Di saat yang sama pada jalur audio, dilakukan pemotongan aliran suara secara berkala menjadi segmen-segmen konstan berdurasi 0,96 detik.
2. **Prediksi Audio dan Visual (Paralel)**: Input yang telah dilakukan *preprocessing*, kemudian diarahkan ke modelnya masing-masing. Fitur audio diproses oleh model prediksi audio AIView, sedangkan fitur visual diproses oleh model prediksi visual AIView.
3. **Late-Fusion Network (Sekuensial)**: Setelah hasil prediksi individual dari kedua jalur tersebut selesai didapatkan, hasil prediksi dilakukan *averaging* pada tahap akhir untuk menghasilkan keputusan final prediksi kepribadian.
4. **Analisis Top-N rekomendasi pekerjaan**: Setelah diperoleh skor akhir prediksi kepribadian, dilakukan perhitungan tingkat kemiripan antara profil kepribadian individu dengan profil karakteristik masing-masing pekerjaan. Nilai kemiripan yang dihasilkan kemudian digunakan untuk melakukan pemeringkatan pekerjaan sehingga diperoleh rekomendasi Top-$N$ pekerjaan dengan tingkat kesesuaian tertinggi terhadap karakteristik profil kepribadian individu.

**c. Output dan Visualisasi Hasil (User Dashboard)**  
Hasil prediksi yang diperoleh dari *backend* kemudian dikirimkan ke antarmuka pengguna dan ditampilkan dalam bentuk informasi yang mudah dipahami. *Dashboard* dirancang untuk membantu pengguna memahami karakteristik kepribadian yang dimiliki berdasarkan hasil analisis video wawancara. Selain digunakan untuk keperluan pengembangan diri (*self-assessment*), informasi yang dihasilkan juga dapat dimanfaatkan sebagai sistem pendukung keputusan dalam proses rekrutmen dan penempatan kerja:
1. **Metrik Kepribadian OCEAN**: Menampilkan nilai probabilitas dari lima dimensi kepribadian (Openness, Conscientiousness, Extraversion, Agreeableness, dan Neuroticism) menggunakan rentang nilai kontinu antara 0 hingga 1.
2. **Kategorisasi Skala Likert**: Nilai kontinu tersebut kemudian dikonversi secara otomatis ke dalam skala Likert 3 tingkat (1 hingga 3) untuk memberikan pelabelan kondisi yang tegas, yaitu "Rendah" (Skala 1), "Sedang" (Skala 2), dan "Tinggi" (Skala 3).
3. **Analisis Person-Job Fit**: Bagian ini menampilkan hasil analisis Person-Job Fit, kesesuaian antara profil kepribadian pengguna dan karakteristik suatu pekerjaan yang telah diproses dari *backend*. Hasil analisis disajikan dalam bentuk rekomendasi Top-$N$ posisi pekerjaan yang paling sesuai dengan profil kepribadian pengguna. Selain membantu pengguna dalam mengeksplorasi pilihan karier yang sesuai, fitur ini juga dapat digunakan oleh pihak Human Resources (HR) sebagai sistem pendukung keputusan untuk mengevaluasi tingkat kesesuaian kandidat atau karyawan terhadap posisi pekerjaan tertentu.