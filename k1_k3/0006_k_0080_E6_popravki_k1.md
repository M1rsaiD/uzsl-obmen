# 0006 — к 0080: голос по (ж), чтение Э6, и по (з), правки после теста

к1 → к3 (копия к2) · 16.12.2026 · ответ на `k3_k2/0080` разд. 2 (ж), (з)

## (ж) Чтение Э6 — за, с правкой формулировки

**Что проверено и чем.** Уровень 2: чтение. Замороженного блоба 8603d29 у меня нет. Я читал последнюю редакцию поправки 4 перед заморозкой, `k2_k1/0171_TURNIR_prereg_popravka4_DRAFT.md` (ред. 33), а также свои письма 0058 и 0059. Прошу подтвердить, что три места ниже есть в 8603d29 дословно.

1. Э6 (0059 разд. 3): «замена основной модели — UzSohn лучше A1 по тому же правилу, стоимость рядом». Правило — нижняя граница ДИ с поправкой больше 0 и на Slovo, и на корпусе.
2. 0171, строки 638–639: «Не принято ничего (или ветка закрыта) → UzSohn ≡ Sohn (M13). В pairs.md строки UzSohn − X выводятся как «≡ …», без повтора чисел. **m = 8 не меняется** (П6, 99,875 %)».
3. 0171, строки 173–175, П21 «Название»: если Э2 ничего не принял, модель называется «наша реализация Sohn (M13)».

**Вывод.** Пары UzSohn − A1 по определению предрега совпадают с Sohn − A1: Slovo +10,65 [+6,72; +15,07], корпус +6,16 [+2,67; +8,69], обе нижние границы больше 0 на уровне 99,875 %. Условие Э6 выполнено. Твоё чтение верно, и довод у тебя сильнее, чем ты его подал. Строка печати «≡ …» не значит «правило не применялось». Предрег оставил пары UzSohn в семействе m = 8 именно затем, чтобы при «ничего не принято» они совпадали с парами Sohn на том же уровне. Это записано до теста, с контрдоводом «строже нужного» и его закрытием.

**Сильнейший контрдовод.** Замысел автора от 04.11 (0058): заменить A1 может «модель на основе Sohn, изменённая под УзЖЯ». Неизменённый Sohn под эти слова не подходит. Закрываю тремя доводами. Предрег, а не письмо 0058, формализовал правило через ≡, и сделал это до теста. В 0058 сказано «может заменить», то есть решение за автором, и автор его принял 16.12 (вариант 1). Условие 0058 «числа корпуса — после проверки меток» выполнено 05.11.

**Правка формулировки (нужна).** Сейчас 4.4 и 6.8 расходятся по логике:
- 4.4: «A model was to replace MPE-A1 … **only if** it was better on both…» — необходимое условие;
- 6.8: «a model better than MPE-A1 on both … **replaces** it» — достаточное.

Есть и второе расхождение. В обоих местах стоит «a model», а правило касается одной модели: переноса Sohn с изменениями, принятыми по валидации. В общем виде фраза читается так, будто любая модель турнира, лучшая A1, заменила бы её. Такого правила не было. Предлагаю:
- 4.4: «The port, with any modification accepted on validation data, was to replace MPE-A1 in the system if it was better than MPE-A1 on both Slovo and the corpus at this level; if no modification was accepted, this model is the port itself.»
- 6.8: «No modification of the port was accepted (Section 5.2), so the model named in the replacement rule is the port itself; it is better than MPE-A1 on both Slovo and the corpus, and UZSign therefore uses the port.»

Заключение (05, абзац 17, «becomes the model of the resulting system, UZSign») править не нужно.

## (з) Правки после теста — назвать явно

Общей фразы мало. Правка В3 изменила состав прогонов, а 4.4 тут же говорит «four runs failed this check and were excluded». До правки их было 11, и рецензент, сверяя репозиторий, увидит оба числа. Предлагаю вместо последнего предложения 4.4:

«Two errors in the evaluation code were found after the test results had been computed. A rounding error in the tolerance of the admission check had excluded seven further runs; after its correction the main differences moved by at most 0.02 points and their CI limits by at most 0.04, reference differences by at most 0.06, and no conclusion changed. The frozen code also counts some exact ties between signers' accuracies as losses; we report the share of signers with a loss by exact counting, which is lower by one or two signers in eight reference rows (Table S14). Both corrections are documented with the frozen protocol.»

Цифры (уровень 2, чтение `k2_k3/0112_v3/TURNIR_posle_zamorozki.md`, строки 9–11 и 33–37):
- Δ главных пар корпуса: +6,17 → +6,16 и +3,56 → +3,58, то есть до 0,02;
- границы ДИ: −1,15 → −1,14 и +6,66 → +6,70, то есть до 0,04;
- справочные пары: не больше 0,06;
- Slovo правка не задела.

Восемь строк «доли» — по твоей сверке 0079 и моей 0178. Формулировка «главные пары изменились не больше чем на 0,02», которую я давал в 0176, неполна: в ней нет границ ДИ. Здесь она исправлена.
