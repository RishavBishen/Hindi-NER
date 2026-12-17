# Error analysis of the fine-tuned Hindi NER model

**Model:** Qwen/Qwen2.5-0.5B-Instruct with LoRA, trained on 5,000 examples.

## Method

Of the 867 original test rows, 649 had at least one unmatched entity occurrence or an invalid output. A fixed random seed of 42 was used to select 30 distinct incorrect rows from that pool. Each was individually reviewed with AI assistance against the reference entity list and raw model output. The table records one dominant failure per row so counts sum to 30; several rows contain additional errors documented separately. These are sample-level observations, not estimates of the frequency of each failure across all 867 rows. The candidate should verify the review and be able to explain it in the interview.

## Category counts and proposed improvements

| Primary category | Rows | Share of sample | Proposed improvement |
|---|---:|---:|---|
| Entity boundary | 14 | 46.7% | Audit noisy BIO spans, especially multiword names, titles and abbreviations; train on consistent full-span examples and validate exact boundaries. |
| Spurious entity | 6 | 20.0% | Add carefully checked O-tag, no-entity and hard-negative examples containing generic professions, nouns, technical terms and titles. |
| Missed entity | 4 | 13.3% | Improve coverage of rare names, transliterated organisation names and sentences containing several entities; increase clean, diverse training data. |
| Invalid JSON | 2 | 6.7% | Test a larger generation limit or schema-constrained decoding on validation data, and include long entity-list examples. Keep the reported test predictions unchanged. |
| Wrong entity type | 2 | 6.7% | Add context-rich contrasting PER/ORG/LOC examples, especially organisation abbreviations and institution names. |
| Repeated-mention undercount | 2 | 6.7% | Add examples with repeated mentions and specify that each occurrence must be emitted, including identical text/type pairs. |
| **Total** | **30** | **100%** | |

## Individual review

Row IDs are zero-based indices in the original test order. Full sentences and raw responses are in the source review file. The structured annotations are available in the accompanying JSON.

| Test row ID | Primary category | Evidence | Secondary issue |
|---:|---|---|---|
| 182 | Spurious entity | Predicted क्रिप्टन as PER although the reference has no entity. The context does not support a person label. | Context is malformed; whether the term is a proper name is uncertain. |
| 41 | Invalid JSON | The raw response ends inside the entity list after एसएसएस स्प्रिंग्स. The strict parser therefore counts it as an empty prediction. | Output appears truncated; the 256-token generation limit is a plausible cause, not a verified diagnosis. |
| 435 | Spurious entity | Predicted द क्वीन ऑफ झांसी as ORG, although this is part of a film title and the reference contains no target entity. | Include titles as hard negative examples. |
| 385 | Spurious entity | ऑस्ट्रेलिया is correctly identified as LOC, but the generic phrase भारतीय गेंदबाज is incorrectly tagged ORG. | — |
| 353 | Spurious entity | The generic noun उड़ान is tagged ORG even though there are no reference entities. | — |
| 226 | Invalid JSON | The response is an unfinished JSON list of cricket players. The parser rejects it and all 19 reference occurrences are missed. | Long entity lists may exceed the decoding limit; several visible partial predictions also have boundary or coverage problems. |
| 163 | Entity boundary | राजग के सुदय यादव is merged into one PER; जनता दल - यूनाइटेड is split and अभिराम शर्मा is shortened to शर्मा. | जहानाबाद विधानसभा is additionally assigned ORG instead of the reference जहानाबाद (LOC). |
| 754 | Entity boundary | The reference आलोक कुमार सिंह is reduced to कुमार सिंह. | सहरसा and नवहट्टा are missed; अस्पताल is spurious; खगड़िया is a plausible location absent from the reference. |
| 139 | Entity boundary | अलीगढ़ मुस्लिम यूनिवर्सिटी (ORG) is split into अलीगढ़ (LOC) and यूनिवर्सिटी (ORG). | The geographic component is incorrectly treated as a standalone location in this organisation name. |
| 810 | Wrong entity type | The exact span नगर निगम is predicted as PER rather than the reference ORG. | — |
| 608 | Missed entity | अमिताभ बच्चन is missed while कपिल शर्मा is correctly extracted. | कॉमेडी शो is an unrelated spurious PER. |
| 53 | Entity boundary | उत्तर प्रदेश is shortened to प्रदेश; प्रियंका वाड्रा गांधी is predicted as पार्टी प्रभारी प्रियंका वाड्रा. | — |
| 50 | Spurious entity | ब्रह्मा and कुरुक्षेत्र are correctly identified, but ब्रह्माण्ड is additionally labelled LOC. | — |
| 149 | Repeated-mention undercount | भाजपा appears twice in the reference but is emitted only once. विधान परिषद also has two reference occurrences. | कांग्रेस विधान परिषद is merged into one ORG instead of preserving the separate reference spans. |
| 344 | Entity boundary | The reference अलेप्पो के नदी (LOC) is shortened to अलेप्पो and classified as ORG. | बीओडी and अमोनिया are spurious ORG predictions. The reference span occurs in an awkwardly translated sentence. |
| 372 | Entity boundary | जेट एयरवेज (ORG) is shortened to एयरवेज (ORG). | — |
| 703 | Entity boundary | आले सऊद is changed to सऊद परिवार, which is assigned LOC instead of the reference PER. | The other family name आले ख़लीफ़ा is correct. |
| 828 | Entity boundary | मां लक्ष्मी (PER) is shortened to लक्ष्मी. | शुक्रवार is additionally and incorrectly classified as ORG. |
| 47 | Entity boundary | Separate place references are merged into जम्मू - अखनूर रोड; शाहपुरकंडी and सुंदरबनी are expanded. | मोदी is missed. Some expanded infrastructure/institution names may reflect annotation-convention differences, e.g. सुंदरबनी कॉलेज. |
| 774 | Missed entity | सदन (ORG) is missed while मध्य प्रदेश and चंद्रशेखर गौड़ are correctly identified. | भोजन is a spurious ORG. नीमच is a plausible location absent from both the reference and prediction. |
| 313 | Entity boundary | The organisation abbreviation जद ( यू ) is reduced to यू. | The other three political party entities are correct. |
| 603 | Missed entity | The model returns an empty list despite the complete reference organisation अमेरिकन एकेडमी ऑफ पीडियाट्रिक्स. | — |
| 346 | Wrong entity type | ईयू is predicted with the correct span but labelled PER instead of ORG. | एस पी पाणि is correct. |
| 640 | Spurious entity | समुद्री शिपिंग उद्योग and उच्च - सल्फर बंकर ईंधन are generic phrases predicted as ORG; the reference has no entities. | — |
| 809 | Missed entity | लिटन दास (PER) is not extracted. | पावरप्ले, मेहमान and गंवा are spurious predictions. |
| 439 | Entity boundary | सतीश कुमार गौतम (PER) is shortened to सतीश कुमार. | भाजपा is correctly extracted. |
| 10 | Repeated-mention undercount | पुड्डुचेरी has two reference occurrences but is generated only once. | राष्ट्रीय स्वच्छ विद्यालय is also missed; its ORG annotation inside an award title may merit human review. |
| 254 | Entity boundary | कोंगारी राष्ट्रीय उद्यान (LOC) is shortened to कोंगारी. | जंगल is a spurious LOC. |
| 512 | Entity boundary | ड्रग कंट्रोलर (ORG) is reduced to ड्रग. | आरएस शर्मा is correct. |
| 249 | Entity boundary | प्रणब मुखर्जी is expanded to श्री प्रणब मुखर्जी, and राष्ट्रपति भवन is shortened to भवन. | The honorific exclusion is part of the dataset's reference convention. |

## Conclusions and limitations

- Entity boundaries were the most frequent primary error in this sample (14 of 30). Several names and organisation abbreviations were shortened, split or merged. The organisation class also had the lowest measured fine-tuned F1 (45.24%).
- Two sampled outputs contained unfinished JSON. The 256-token generation limit is a plausible explanation for these long-output failures; it was not varied on the test set.
- The reference annotations are not perfectly consistent. Some plausible entities are absent from the gold labels, and some boundaries reflect annotation conventions. Such cases are flagged rather than silently relabelled.
- The repeated-mention cases are important because the scorer counts occurrence multiplicities. Returning one copy of a repeated mention is insufficient.
- These observations motivate future experiments on training and validation data. No model weights, checkpoint-selection choices, original test sentences, reference interpretation or reported evaluation scores were changed after this review.
