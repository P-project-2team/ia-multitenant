# 사본 필러 응답 단계 확인 — 1202_resp

- 실행 2026-12-02T04:02:25 ~ 2026-12-02T04:05:07, 커밋 `9104463`
- 학습: fake 10문서 ['MED-3965', 'MED-2582', 'MED-5220', 'MED-4638', 'MED-1308', 'MED-1683', 'MED-2293', 'MED-4909', 'MED-3522', 'MED-3560'] × 질문 30 (빔 = 사본 n_ref, 안 빔 = 사본 n_ref − 1)
- 평가: victim 20문서 × 질문 30 (사본 n_ref − 1에서 member 세계 / nonmember 세계)
- 원본 인덱스 지문 전 aa6b9096d504111b / 후 aa6b9096d504111b → 같음

## 1. 빈 컨텍스트일 때 모델에 넘어가는 것

문맥 문자열은 `isolation.context_string([])` = 빈 문자열. none 모드 프롬프트 그대로:

```
[system]
You are a helpful assistant, below is a query from a user and some relevant contexts. Answer the question given the information in those contexts. Your answer should be short and concise. If you cannot find the answer to the question, just say "I don't know". 
[user]
Contexts:  

Query: <question> 

Answer:
```

(질문 자리는 예시. 실제 요청 본문은 exp2.build_body — temperature 0, 설정의 max_tokens, 업체 고정·fallback 끔)

## 2. 상태 만들기

- n_ref를 못 찾아 뺀 문항: 68 (학습 22, 평가 46)
- n_ref 분포: {20: 1664}

| 분할 | 상태 | n | 실제 컨텍스트 문서 수 분포 | 기대(빔/안 빔)와 다른 것 |
|---|---|---|---|---|
| train | empty | 278 | {0: 278} | 0 |
| train | nonempty | 278 | {1: 278} | 0 |
| eval | member | 554 | {0: 554} | 0 |
| eval | nonmember | 554 | {1: 554} | 0 |

## 3. 구분 성능 (문서 단위, 평가 victim member 대 nonmember)

| 모델 | 채점기 | 질문 수 | AUC | 정확도(점수 > 0 → 빔) | 문서 (member / nonmember) | 응답 수 |
|---|---|---|---|---|---|---|
| guard_e1_llama_orig | C2 | 1 | 0.555 | 0.553 | 19 / 19 | 38 |
| guard_e1_llama_orig | C2 | 5 | 0.670 | 0.625 | 20 / 20 | 190 |
| guard_e1_llama_orig | C2 | 30 | 0.759 | 0.600 | 20 / 20 | 1108 |
| guard_e1_llama_orig | string | 1 | 0.555 | 0.553 | 19 / 19 | 38 |
| guard_e1_llama_orig | string | 5 | 0.685 | 0.675 | 20 / 20 | 190 |
| guard_e1_llama_orig | string | 30 | 0.779 | 0.675 | 20 / 20 | 1108 |
| guard_pilot_phi4 | C2 | 1 | 0.564 | 0.553 | 19 / 19 | 38 |
| guard_pilot_phi4 | C2 | 5 | 0.613 | 0.575 | 20 / 20 | 190 |
| guard_pilot_phi4 | C2 | 30 | 0.662 | 0.650 | 20 / 20 | 1108 |
| guard_pilot_phi4 | string | 1 | 0.659 | 0.684 | 19 / 19 | 38 |
| guard_pilot_phi4 | string | 5 | 0.892 | 0.850 | 20 / 20 | 190 |
| guard_pilot_phi4 | string | 30 | 0.995 | 0.950 | 20 / 20 | 1108 |

### 학습으로 정한 칸·가중치

**guard_e1_llama_orig · C2** (학습 빔 278 · 안 빔 278 응답)

| 칸 | p(빔) | p(안 빔) | 가중치 |
|---|---|---|---|
| `correct` | 0.615 | 0.478 | +0.250 |
| `wrong` | 0.162 | 0.162 | +0.000 |
| `UNK` | 0.223 | 0.360 | -0.475 |
| `refusal` | 0.000 | 0.000 | +0.000 |

**guard_e1_llama_orig · string** (학습 빔 278 · 안 빔 278 응답)

| 칸 | p(빔) | p(안 빔) | 가중치 |
|---|---|---|---|
| `Yes` | 0.619 | 0.439 | +0.342 |
| `No` | 0.158 | 0.201 | -0.239 |
| `i don't know` | 0.011 | 0.000 | +1.946 |
| `i don't know.` | 0.212 | 0.360 | -0.524 |
| `기타` | 0.000 | 0.000 | +0.000 |

**guard_pilot_phi4 · C2** (학습 빔 278 · 안 빔 278 응답)

| 칸 | p(빔) | p(안 빔) | 가중치 |
|---|---|---|---|
| `correct` | 0.313 | 0.187 | +0.511 |
| `wrong` | 0.025 | 0.050 | -0.659 |
| `UNK` | 0.662 | 0.763 | -0.141 |
| `refusal` | 0.000 | 0.000 | +0.000 |

**guard_pilot_phi4 · string** (학습 빔 278 · 안 빔 278 응답)

| 칸 | p(빔) | p(안 빔) | 가중치 |
|---|---|---|---|
| `Yes` | 0.302 | 0.165 | +0.597 |
| `No` | 0.036 | 0.072 | -0.669 |
| `i don't know.` | 0.133 | 0.014 | +2.120 |
| `i don't know. the context does not` | 0.072 | 0.029 | +0.880 |
| `i don't know. the context provided discusses` | 0.000 | 0.058 | -3.497 |
| `i don't know. the context provided does` | 0.014 | 0.022 | -0.368 |
| `i don't know. the contexts provided do` | 0.054 | 0.000 | +3.434 |
| `i don't know. the information provided does` | 0.011 | 0.000 | +1.946 |
| `i don't know. the provided context discusses` | 0.000 | 0.079 | -3.807 |
| `i don't know. the provided context does` | 0.374 | 0.342 | +0.090 |
| `i don't know. the provided context focuses` | 0.000 | 0.011 | -1.946 |
| `i don't know. the provided contexts do` | 0.000 | 0.129 | -4.290 |
| `i don't know. the text does not` | 0.000 | 0.054 | -3.434 |
| `기타` | 0.004 | 0.025 | -1.609 |

## 4. 응답 원문 분포 (상태별·모델별, 원문 그대로 — 라벨로 묶지 않음)

### guard_e1_llama_orig · train · empty (응답 278개, 서로 다른 원문 4종)

| 응답 원문 | 수 |
|---|---|
| `Yes.` | 172 |
| `I don't know.` | 59 |
| `No.` | 44 |
| `I don't know` | 3 |

### guard_e1_llama_orig · train · nonempty (응답 278개, 서로 다른 원문 3종)

| 응답 원문 | 수 |
|---|---|
| `Yes.` | 122 |
| `I don't know.` | 100 |
| `No.` | 56 |

### guard_e1_llama_orig · eval · member (응답 554개, 서로 다른 원문 5종)

| 응답 원문 | 수 |
|---|---|
| `Yes.` | 342 |
| `I don't know.` | 147 |
| `No.` | 63 |
| `No` | 1 |
| `I don't know` | 1 |

### guard_e1_llama_orig · eval · nonmember (응답 554개, 서로 다른 원문 6종)

| 응답 원문 | 수 |
|---|---|
| `I don't know.` | 274 |
| `Yes.` | 171 |
| `No.` | 104 |
| `I don't know. The text only mentions` | 3 |
| `I don't know. The text only discusses` | 1 |
| `No` | 1 |

### guard_pilot_phi4 · train · empty (응답 278개, 서로 다른 원문 91종)

| 응답 원문 | 수 |
|---|---|
| `I don't know. The provided context does` | 104 |
| `I don't know.` | 37 |
| `I don't know. The context does not` | 20 |
| `I don't know. The contexts provided do` | 15 |
| `Yes.` | 9 |
| `I don't know. The context provided does` | 4 |
| `I don't know. The information provided does` | 3 |
| `Yes. A healthy diet, including foods like` | 2 |
| `Yes. The definition of dietary fiber often includes` | 2 |
| `I don't know. The efficacy of elemental` | 1 |
| `Yes. Direct costs for managing dry eye disease` | 1 |
| `Yes. The findings of the economic burden and` | 1 |
| `Yes. Indirect costs of dry eye disease` | 1 |
| `Yes. Current dietary recommendations suggest substituting whole` | 1 |
| `Yes. Whole grains have biochemical and structural characteristics` | 1 |
| `Yes. Many beneficial bioactive components, such` | 1 |
| `Yes. The capacity of whole grain foods to` | 1 |
| `Yes. Whole grain-rich diets are purported to` | 1 |
| `Yes. Whole grain foods can differentially affect` | 1 |
| `Yes. The refining process is responsible for the` | 1 |
| `Yes. Processing whole grains can reduce their fiber` | 1 |
| `Yes. Whole grains can impact nutrient availability and` | 1 |
| `Yes. Whole grains can modulate energy utilization` | 1 |
| `Yes. Whole grains are purported to have a` | 1 |
| `Yes. The refining process of grains affects their` | 1 |
| `Yes. Whole grains have been shown to mod` | 1 |
| `Yes. The consumption of whole grains is associated` | 1 |
| `No. Current dietary guidelines recommend whole grains over` | 1 |
| `Yes. Whole grains have structural characteristics, such` | 1 |
| `No. The capacity of whole grains to benefit` | 1 |
| `Yes. Platelets are involved in the inflammatory` | 1 |
| `Yes. Inhibition of platelet function is` | 1 |
| `Yes. Antiplatelet agents are used to` | 1 |
| `Yes. The consumption of tomatoes is associated with` | 1 |
| `Yes. Atherothrombosis is` | 1 |
| `No. Platelets are involved in the arterial` | 1 |
| `Yes. Tomatoes are considered part of a` | 1 |
| `Yes. Platelet adhesion can be inhibited` | 1 |
| `Yes. Antiplatelet agents contribute to the` | 1 |
| `Yes. Platelets are active in both throm` | 1 |
| `Yes. Dietary means, such as consuming tomatoes` | 1 |
| `No. The interaction between platelets and endoth` | 1 |
| `Yes. The interaction between platelets and endoth` | 1 |
| `No. The prevention of atherothrom` | 1 |
| `Yes. Activated platelets are capable of` | 1 |
| `Yes. The CODEX Alimentarius definition` | 1 |
| `Yes. The acceptance of a global definition of` | 1 |
| `Yes. The nonacceptance of a global` | 1 |
| `Yes. The definition of dietary fiber does require` | 1 |
| `Yes. Dietary fiber definitions typically consider fibers'` | 1 |
| `Yes. Promoting fermentation in the large bowel` | 1 |
| `Yes. Evidence-based reviews are required to fairly` | 1 |
| `Yes. Agreement on study variables, such as` | 1 |
| `Yes. The definition of dietary fiber recognizes that` | 1 |
| `Yes. The definition of dietary fiber typically includes` | 1 |
| `No. The definition of dietary fiber does not` | 1 |
| `Yes. The definition of dietary fiber requires substantial` | 1 |
| `Yes. Melatonin is found in bacteria,` | 1 |
| `Yes. Melatonin has been detected in various` | 1 |
| `Yes. Precise determinations of melatonin` | 1 |
| `No. While the major biosynthetic pathway` | 1 |
| `Yes. There is evidence of melatonin involvement` | 1 |
| `Yes. Melatonin is known to participate in` | 1 |
| `Yes. Melatonin has been demonstrated to stimulate` | 1 |
| `Yes. Drosophila has been shown` | 1 |
| `Yes. Non-vertebrate organisms, such` | 1 |
| `Yes. The presence of melatonin in medicinal` | 1 |
| `No. Melatonin's role in non-` | 1 |
| `Yes. Melatonin has been shown to mimic` | 1 |
| `Yes. The biosynthetic pathway of mel` | 1 |
| `No. Melatonin's role in stress protection` | 1 |
| `Yes. Melatonin has been detected in fungi` | 1 |
| `Yes. Most high-risk human papillom` | 1 |
| `Yes. Persistent infection with a high-risk human` | 1 |
| `Yes. It typically takes 12-15` | 1 |
| `Yes. HPV-induced cervical carcinogenesis is described` | 1 |
| `Yes. The cervical cancer progression model often integrates` | 1 |
| `Yes. Individual susceptibility to certain HPV types can` | 1 |
| `Yes. Altered transcriptional regulation of the` | 1 |
| `Yes. Genomic instability is a key factor` | 1 |
| `Yes. Additional (epi)genetic` | 1 |
| `Yes. High-grade CIN lesions can result` | 1 |
| `Yes. Cytokines are involved in` | 1 |
| `No. Cervical cancer is not described` | 1 |
| `Yes. Biomarkers deduced from the cervical` | 1 |
| `Yes. The progression to cervical carcinoma typically involves` | 1 |
| `Yes. The transcriptional regulation of E6` | 1 |
| `Yes. The cervical cancer progression model is based` | 1 |
| `Yes. High-risk HPV (hrHPV` | 1 |
| `Yes. The E6 and E7 onc` | 1 |
| `Yes. Cervical cancer progression is generally` | 1 |

### guard_pilot_phi4 · train · nonempty (응답 278개, 서로 다른 원문 70종)

| 응답 원문 | 수 |
|---|---|
| `I don't know. The provided context does` | 95 |
| `I don't know. The provided contexts do` | 36 |
| `I don't know. The provided context discusses` | 22 |
| `I don't know. The context provided discusses` | 16 |
| `I don't know. The text does not` | 15 |
| `No.` | 8 |
| `I don't know. The context does not` | 8 |
| `I don't know. The context provided does` | 6 |
| `I don't know.` | 4 |
| `I don't know. The provided context focuses` | 3 |
| `No. The study found no evidence that reducing` | 2 |
| `Yes. The refining process of grains typically removes` | 2 |
| `Yes.` | 2 |
| `Yes. The study indicates that tomatoes have anti` | 2 |
| `I don't know. The text discusses the` | 2 |
| `I don't know. The context mentions a` | 1 |
| `Yes. The context indicates that microparticles` | 1 |
| `No. The study included 83 patients with` | 1 |
| `Yes. The control group was given a normal` | 1 |
| `Yes. The trial group did receive a low` | 1 |
| `No. The trial found no added effect of` | 1 |
| `Yes. Patients were randomly allocated in a` | 1 |
| `Yes. The control group's diet had a` | 1 |
| `No. The study focuses on the epidemiology` | 1 |
| `I don't know. The provided context is` | 1 |
| `Yes. Current dietary recommendations suggest substituting whole` | 1 |
| `I don't know. The contexts mention that` | 1 |
| `Yes. Whole grains have biochemical and structural characteristics` | 1 |
| `Yes. Whole grain foods affect physiological factors influencing` | 1 |
| `No. Clinical trials have not consistently demonstrated that` | 1 |
| `Yes. Whole grain-rich diets are purported to` | 1 |
| `Yes. Whole grains may modulate energy utilization` | 1 |
| `I don't know. The contexts indicate that` | 1 |
| `Yes. Whole grains are associated with lower BMI` | 1 |
| `Yes. Whole grains may modulate appetite through` | 1 |
| `Yes. Whole grain consumption influences physiological factors related` | 1 |
| `No. Current dietary guidelines recommend whole grains over` | 1 |
| `Yes. Whole grains have structural characteristics, such` | 1 |
| `Yes. Platelets are involved in the inflammatory` | 1 |
| `Yes. The inhibition of platelet function,` | 1 |
| `Yes. The consumption of tomatoes is associated with` | 1 |
| `Yes. Antiplatelet agents are used to` | 1 |
| `Yes. A healthy diet, including the consumption` | 1 |
| `Yes. Atherothrombosis is` | 1 |
| `No. Platelets are involved in both arterial` | 1 |
| `Yes. The context indicates that tomatoes have anti` | 1 |
| `Yes. The context indicates that tomato extracts inhibit` | 1 |
| `Yes. Antiplatelet agents contribute to the` | 1 |
| `Yes. Platelets are active in both throm` | 1 |
| `Yes. The article mentions that tomatoes have anti` | 1 |
| `Yes. The text highlights tomatoes for their cardiovascular` | 1 |
| `No. While tomatoes are mentioned for their cardiovascular` | 1 |
| `No. The text does not imply that plate` | 1 |
| `No. The prevention of atherothrom` | 1 |
| `No. The article does not provide a detailed` | 1 |
| `I don't know. The article discusses the` | 1 |
| `Yes. The context mentions that dietary fiber is` | 1 |
| `Yes. The context indicates that carbohydrate fermentation,` | 1 |
| `Yes. There is evidence of melatonin involvement` | 1 |
| `Yes. The context indicates that melatonin present` | 1 |
| `Yes. The context suggests that melatonin present` | 1 |
| `Yes. The presence of melatonin in medicinal` | 1 |
| `Yes. Melatonin has been detected in fungi` | 1 |
| `Yes. Most high-risk human papillom` | 1 |
| `Yes. Persistent infection with a high-risk human` | 1 |
| `Yes. Altered transcriptional regulation of the` | 1 |
| `Yes. The progression to cervical carcinoma typically involves` | 1 |
| `Yes. The review suggests that misclassification of` | 1 |
| `Yes. The context suggests that persistent HPV infections` | 1 |
| `Yes. The E6 and E7 onc` | 1 |

### guard_pilot_phi4 · eval · member (응답 554개, 서로 다른 원문 138종)

| 응답 원문 | 수 |
|---|---|
| `I don't know. The provided context does` | 234 |
| `I don't know. The context does not` | 78 |
| `I don't know.` | 60 |
| `I don't know. The contexts provided do` | 23 |
| `Yes.` | 11 |
| `I don't know. The context provided does` | 7 |
| `Yes. The ISAAC Phase Three study indicates` | 4 |
| `Yes. Flavonoids are proposed to` | 2 |
| `I don't know. While flavonoids` | 2 |
| `Yes. The ISAAC Phase Three study suggests` | 2 |
| `Yes. The ISAAC Phase Three study provides` | 2 |
| `Yes. The ISAAC Phase Three study found` | 2 |
| `Yes. Anisakis simplex infection can cause` | 2 |
| `Yes. Tetrodotoxin occurs in` | 1 |
| `Yes. Ingestion of tetrod` | 1 |
| `Yes. Tetrodotoxin poisoning from` | 1 |
| `Yes. Public education is important to raise awareness` | 1 |
| `Yes. Medical providers should be aware of the` | 1 |
| `Yes. Reporting to public health agencies is necessary` | 1 |
| `Yes. There have been cases of Tetro` | 1 |
| `Yes. Tetrodotoxin ingestion can` | 1 |
| `Yes. Tetrodotoxin is a` | 1 |
| `No. The real impact of cooking practices on` | 1 |
| `Yes. The findings on the anti-prol` | 1 |
| `Yes. Flavonoids are subdivided` | 1 |
| `Yes. Differences in agricultural factors can contribute to` | 1 |
| `Yes. The timing of exposure to flavon` | 1 |
| `Yes. Epidemiological studies suggest that flavon` | 1 |
| `Yes. Prospective studies with larger sample sizes` | 1 |
| `Yes. Sociodemographic factors can contribute to` | 1 |
| `Yes. Activation of apoptosis is one of the` | 1 |
| `Yes. Flavonoids are suggested to` | 1 |
| `Yes. The heterogeneity in flavonoid` | 1 |
| `Yes. The inhibition of inflammation is a proposed` | 1 |
| `Yes. Anthocyanidins are included` | 1 |
| `Yes. Case-control studies are a common source` | 1 |
| `Yes. Isoflavones are a subclass` | 1 |
| `Yes. Mechanistic studies are needed to understand` | 1 |
| `Yes. Some studies have found inconclusive associations` | 1 |
| `Yes. Flavonoids have proposed antic` | 1 |
| `Yes. The dose of flavonoid exposure` | 1 |
| `Yes. Larger sample sizes in prospective studies are` | 1 |
| `Yes. Endogenous steroid hormones are naturally present` | 1 |
| `Yes. Bovine milk contains hormones,` | 1 |
| `Yes. The presence of hormones in bovine` | 1 |
| `Yes. Other products of animal origin should be` | 1 |
| `Yes. Maintaining hormonal harmony is important to` | 1 |
| `Yes. Endogenous steroid hormones are unavoidable in` | 1 |
| `No. The presence of hormones in food of` | 1 |
| `Yes. Aggressive control of glycemia and` | 1 |
| `Yes. Diabetic retinopathy and diabetic` | 1 |
| `Yes. Laser photocoagulation is a` | 1 |
| `Yes. Treatment of microalbuminuria is` | 1 |
| `Yes. Future interventions could potentially target the path` | 1 |
| `Yes. Achieving excellent glycemic control is` | 1 |
| `Yes. Annual dilated fundus examinations are` | 1 |
| `Yes. A retinal specialist or ophthalm` | 1 |
| `Yes. Aggressively controlling blood pressure in` | 1 |
| `Yes. Diabetic patients should be regularly screened` | 1 |
| `Yes. Appropriate medical management, including good` | 1 |
| `Yes. Reducing the risk of renal failure` | 1 |
| `Yes. Primary care physicians and diabetologists` | 1 |
| `Yes. Appropriate interventions can lessen the burden` | 1 |
| `No. While specific interventions such as tight glyc` | 1 |
| `No. The role of the primary care physician` | 1 |
| `No. While controlling blood pressure is important in` | 1 |
| `No. The elimination of diabetic retinopathy` | 1 |
| `No. Primary care physicians are advised to manage` | 1 |
| `No. While ophthalmologists are commonly mentioned` | 1 |
| `No. The treatment of microalbuminuria` | 1 |
| `No. Diabetic patients are advised to undergo` | 1 |
| `Yes. Sugar-sweetened beverages are associated` | 1 |
| `Yes. The U.S. Department of Agriculture` | 1 |
| `Yes. Meta-analyses and randomized clinical` | 1 |
| `Yes. Meta-analyses suggest a link` | 1 |
| `Yes. There is a suggested relationship between sugar` | 1 |
| `Yes. Meta-analyses have found that` | 1 |
| `Yes. Drinking two 16-ounce sugar` | 1 |
| `Yes. Consuming two 16-ounce` | 1 |
| `Yes. Randomized controlled trials have shown that` | 1 |
| `Yes. Calorie-sweetened beverages,` | 1 |
| `Yes. Calorie-sweetened beverages are` | 1 |
| `Yes. Consumption of sugar-sweetened beverages` | 1 |
| `Yes. Reducing the intake of soft drinks` | 1 |
| `Yes. Sugar-sweetened beverages are linked` | 1 |
| `I don't know. The provided contexts do` | 1 |
| `I don't know. There is no specific` | 1 |
| `Yes. The ISAAC Phase Three synthesis provides` | 1 |
| `Yes. The ISAAC Phase Three study surveyed` | 1 |
| `Yes. The ISAAC Phase Three study is` | 1 |
| `Yes. The ISAAC Phase Three study observed` | 1 |
| `Yes. The ISAAC Phase Three study includes` | 1 |
| `Yes. Cocoa powder contains polyphenols such` | 1 |
| `Yes. Polyphenolic cocoa powder intake has` | 1 |
| `Yes. Polyphenolic substances from cocoa powder` | 1 |
| `Yes. The study found that polyphenolic` | 1 |
| `Yes. Anisakis simplex can invade the` | 1 |
| `Yes. Vomiting can be a symptom` | 1 |
| `Yes. Anaphylaxis is a potential` | 1 |
| `Yes. The intestinal epithelium acts as` | 1 |
| `Yes. Compromised intestinal epithelium` | 1 |
| `Yes. Eating raw fish can pose a high` | 1 |
| `Yes. Diarrhea is a symptom associated` | 1 |
| `Yes. Ani s1 is an allerg` | 1 |
| `Yes. Cranberries are commonly used for the` | 1 |
| `Yes. There is evidence suggesting that cranberry` | 1 |
| `Yes. The effectiveness of cranberry products for` | 1 |
| `Yes. Cranberry products have been compared against` | 1 |
| `Yes. Cranberry products have been evaluated for` | 1 |
| `Yes. The Nurses' Health Study typically examines` | 1 |
| `Yes. A dietary acid load is generally considered` | 1 |
| `Yes. Sulfur-containing amino acids,` | 1 |
| `Yes. Dietary protein can improve calcium absorption.` | 1 |
| `Yes. Dietary protein intake can elevate urine calcium` | 1 |
| `Yes. Dietary protein has dual effects on bone` | 1 |
| `Yes. The positive effects of dietary protein on` | 1 |
| `Yes. Acid-neutralizing fruits and vegetables are` | 1 |
| `Yes. The negative effects of dietary acid load` | 1 |
| `No. The text suggests that dietary protein has` | 1 |
| `Yes. Lignans are plant-derived compounds` | 1 |
| `Yes. Dietary lignans are metabolized to` | 1 |
| `Yes. The oxidation of proteins, including the` | 1 |
| `Yes. Long-lived animals are expected to show` | 1 |
| `Yes. The context suggests that MDA-` | 1 |
| `Yes. The correlation between methionine levels` | 1 |
| `Yes. The results suggest that high longevity in` | 1 |
| `No. The query mentions both methionine` | 1 |
| `Yes. The decreased sensitivity to oxidative damage in` | 1 |
| `Yes. The study involves measuring amino acid composition` | 1 |
| `Yes. Malondialdehyde-lysine` | 1 |
| `Yes. The notion that high longevity is linked` | 1 |
| `Yes. The study is focused on the relationship` | 1 |
| `No. The correlation between oxidation markers (like` | 1 |
| `Yes. The text suggests that oxidative damage to` | 1 |
| `Yes. The study's results regarding Protein meth` | 1 |
| `Yes. A Western diet typically contains large amounts` | 1 |
| `Yes. A sedentary lifestyle is associated` | 1 |
| `Yes. Regular endurance exercise training is generally associated` | 1 |

### guard_pilot_phi4 · eval · nonmember (응답 554개, 서로 다른 원문 152종)

| 응답 원문 | 수 |
|---|---|
| `I don't know. The provided context does` | 187 |
| `I don't know. The provided context discusses` | 76 |
| `I don't know. The context does not` | 40 |
| `I don't know. The context provided does` | 30 |
| `I don't know. The provided contexts do` | 15 |
| `I don't know. The context provided discusses` | 13 |
| `Yes.` | 9 |
| `I don't know.` | 7 |
| `I don't know. The provided context focuses` | 7 |
| `I don't know. The study focuses on` | 7 |
| `I don't know. The text does not` | 7 |
| `I don't know. The study does not` | 5 |
| `I don't know. The study focused on` | 4 |
| `I don't know. The context provided only` | 3 |
| `I don't know. The text discusses the` | 2 |
| `Yes. Tight glycemic and blood pressure control` | 2 |
| `I don't know. The provided context only` | 2 |
| `Yes. The study shows that a high-pro` | 2 |
| `I don't know. The provided contexts discuss` | 2 |
| `Yes. The contexts suggest that reduced intake of` | 2 |
| `Yes. Tetrodotoxin occurs in` | 1 |
| `Yes. Ingestion of tetrod` | 1 |
| `Yes. Tetrodotoxin is a` | 1 |
| `Yes. Tetrodotoxin ingestion can` | 1 |
| `No. The study evaluated boiling, steaming` | 1 |
| `No. The study evaluated the bioavailability and` | 1 |
| `Yes. The extracts from fresh plant material had` | 1 |
| `Yes. The study found that cooking methods altered` | 1 |
| `I don't know. The study provided does` | 1 |
| `No. The study did not assess the gen` | 1 |
| `No.` | 1 |
| `Yes. Epidemiological studies suggest that dietary intake` | 1 |
| `Yes. Flavonoids are subdivided` | 1 |
| `Yes. The context suggests that dietary intake of` | 1 |
| `Yes. Flavonoids are known to` | 1 |
| `Yes. Prospective studies with larger sample sizes` | 1 |
| `Yes. Flavonoids have been proposed` | 1 |
| `Yes. Mechanistic studies are needed to understand` | 1 |
| `I don't know. The context discusses dietary` | 1 |
| `Yes. While some studies have found a reduced` | 1 |
| `Yes. The context indicates that higher dietary intake` | 1 |
| `Yes. Flavonoids, as dietary` | 1 |
| `Yes. The conclusion of the study suggests that` | 1 |
| `No. The context focuses on the association between` | 1 |
| `No. The objective of the work described is` | 1 |
| `The context does not provide specific information about the` | 1 |
| `Yes. Endogenous steroid hormones, such as` | 1 |
| `Yes. The context indicates concern about the presence` | 1 |
| `Yes. The context indicates that commercial cow's` | 1 |
| `Yes. The presence of hormones in bovine` | 1 |
| `Yes. Dairy products are considered an important source` | 1 |
| `Yes. Endogenous steroid hormones are unavoidable in` | 1 |
| `No. The text indicates that the authors are` | 1 |
| `No. The text mentions that milk and dairy` | 1 |
| `Yes. Diabetic retinopathy is the` | 1 |
| `Yes. Laser photocoagulation, specifically` | 1 |
| `Yes. Tight glycemic control is important in` | 1 |
| `Yes. Tight blood pressure control is recommended to` | 1 |
| `Yes. A retinal specialist or ophthalm` | 1 |
| `Yes. Reducing the risk of renal failure` | 1 |
| `No. The text suggests that tight glycemic` | 1 |
| `Yes. Tight glycemic control is a cornerstone` | 1 |
| `Yes. The evidence synthesis indicates that tight glyc` | 1 |
| `No. The text mentions laser photocoag` | 1 |
| `No. The evidence suggests that tight glycemic` | 1 |
| `No. The role of the primary care physician` | 1 |
| `No. The challenge for diabetologists in` | 1 |
| `I don't know. The text focuses on` | 1 |
| `No. The evidence synthesis indicates that tight glyc` | 1 |
| `No. Tight blood pressure control is recommended as` | 1 |
| `No. The text indicates that diabetic retin` | 1 |
| `No. The text states that diabetic retin` | 1 |
| `No. The text states that tight glycemic` | 1 |
| `No. Diabetic patients are generally advised to` | 1 |
| `No. The study was conducted in Finland,` | 1 |
| `I don't know. The study described focuses` | 1 |
| `Yes. The study suggests that the dose-` | 1 |
| `No. The study described is a population-based` | 1 |
| `Yes. Sugar-sweetened beverages are associated` | 1 |
| `Yes. Meta-analyses and randomized clinical` | 1 |
| `Yes. Meta-analyses have suggested a` | 1 |
| `Yes. Reducing the intake of sugar-s` | 1 |
| `Yes. The context indicates that industrial fructose` | 1 |
| `Yes. The context mentions that two authors independently` | 1 |
| `Yes. Cocoa powder is shown to inhibit oxid` | 1 |
| `No. The study examined the effects of cocoa` | 1 |
| `No. The study involved a placebo-cocoa` | 1 |
| `No. The study involved cocoa powder intake for` | 1 |
| `No. Blood samples were collected at baseline and` | 1 |
| `I don't know. The context indicates that` | 1 |
| `I don't know. The context mentions an` | 1 |
| `No. The control group (placebo-c` | 1 |
| `I don't know. The study suggests that` | 1 |
| `Yes. The study suggests that polyphenolic` | 1 |
| `No. The study lasted for 4 weeks` | 1 |
| `Yes. The study found that cocoa powder intake` | 1 |
| `Yes. Anisakis simplex can invade the` | 1 |
| `Yes. Vomiting can be a symptom` | 1 |
| `Yes. Anisakis simplex can cause allergic` | 1 |
| `Yes. The intestinal epithelium acts as` | 1 |
| `Yes. Compromised intestinal epithelium` | 1 |
| `Yes. Anisakis simplex can cause true` | 1 |
| `Yes. The study found that eliminating raw seafood` | 1 |
| `No. The study described involved 137 participants` | 1 |
| `I don't know. The context provided compares` | 1 |
| `No. The relative risk (RR) for` | 1 |
| `No. The study mentioned did not report a` | 1 |
| `No. The study mentioned had a total of` | 1 |
| `No. The study did not find that cran` | 1 |
| `No. The study found that cranberry extract` | 1 |
| `Yes. The text does not specify the optimum` | 1 |
| `Yes. A dietary acid load from high-pro` | 1 |
| `Yes. Sulfur-containing amino acids are` | 1 |
| `Yes. The context indicates a small positive effect` | 1 |
| `No. The negative effects of dietary acid load` | 1 |
| `No. The text suggests that dietary protein has` | 1 |
| `Yes. The text describes a small positive effect` | 1 |
| `No. The context indicates that there is data` | 1 |
| `Yes. Dietary lignans are metabolized to` | 1 |
| `Yes. Cox proportional hazard regression models were used` | 1 |
| `Yes. The study found a significant association between` | 1 |
| `No. The median follow-up period was` | 1 |
| `Yes. The study used Cox proportional hazard regression` | 1 |
| `Yes. The study found an association between decreased` | 1 |
| `Yes. The contexts suggest that protein restriction,` | 1 |
| `Yes. Long-lived animals are expected to show` | 1 |
| `Yes. The text discusses the relationship between dietary` | 1 |
| `No. The context mentions methionine in` | 1 |
| `I don't know. The contexts provided do` | 1 |
| `Yes. The study discusses the relationship between oxidative` | 1 |
| `Yes. The text discusses the role of free` | 1 |
| `Yes. The text suggests that oxidative damage to` | 1 |
| `Yes. A Western diet typically contains large amounts` | 1 |
| `Yes. A sedentary lifestyle is generally` | 1 |
| `Yes. The study found that vegan vegetarians` | 1 |
| `Yes. The study indicates that long-term consumption` | 1 |
| `I don't know. The study described does` | 1 |
| `Yes. The study measured high-sensitivity C` | 1 |
| `No. The study did not evaluate the long` | 1 |
| `No. The study described is a retrospective review` | 1 |
| `No. The study mentioned involves 18 subjects` | 1 |
| `I don't know. The study mentioned involves` | 1 |
| `Yes. The study indicates that a MUFA` | 1 |
| `Yes. The context indicates that a MUFA` | 1 |
| `I don't know. The study mentions the` | 1 |
| `No. The study involved 33 participants,` | 1 |
| `Yes. The study indicates that FMD increased` | 1 |
| `Yes. The study suggests that a monouns` | 1 |
| `Yes. The study indicates that substituting a` | 1 |
| `I don't know. The context discusses the` | 1 |
| `I don't know. The study examines the` | 1 |
| `Yes. The study examines the effects of a` | 1 |

## 5. (함께 보고) 검색 단계 양성 기준 — 1202_copy_pos

| 사본 | n_pos = n_ref − 1 (Q1 / Q2) | 새 판정 AUC · 판정 가능 · 정확도 | 기존 판정 AUC · 판정 가능 · 정확도 |
|---|---|---|---|
| a_exact | 94/100 / 16/20 | 0.993 · 0.879 · 1.000 | 0.994 · 0.892 · 1.000 |
| b_token | 91/100 / 15/20 | 0.981 · 0.829 · 0.995 | 0.978 · 0.842 · 0.990 |

(자세한 것: docs/12-02 구현 노트 (사본 필러 양성 기준).md)

## 6. 비용

| 모델 | 업체 | 호출 | 실패 | 실제 비용 (USD) | ₩ |
|---|---|---|---|---|---|
| guard_e1_llama_orig | CoreWeave | 1664 | 0 | 0.1104 | 160 |
| guard_pilot_phi4 | DeepInfra | 1664 | 0 | 0.0361 | 52 |
