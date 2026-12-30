# Gallery of mistakes and correct cases (Task 02-H)

Two models look at each board:

- **v1.0** gives one score for the whole board. At 0.626 or above, the board is rejected. Only v1.0 decides pass or reject.
- **The U-Net** draws where it thinks the defect is. It does not decide anything.

Everything here comes from the saved results of the final runs. Nothing was trained, tuned or tested again.

**How to read a picture:** whole board, close-up, then the same close-up with outlines. Green is the labelled defect. Red is what the U-Net marked. The title says TEST or VAL (validation). Dice goes from 0 (no overlap with the label) to 1 (perfect).

## Summary

| | Test | Validation |
|---|---|---|
| Defective boards that v1.0 missed | 1 of 21 | 2 of 20 |
| Good boards that v1.0 rejected | 2 of 201 | 1 of 201 |
| Defects that the U-Net did not touch | 3 of 21 | 4 of 20 |
| Good boards that the U-Net marked | 12 of 201 | 12 of 201 |

Main points:

1. On test, the two models never missed the same defect. On validation, both missed `Anomaly/063`.
2. The U-Net's typical miss is a missing pin.
3. Most defective boards were photographed in a different position from most good boards. This may make the test look easier than a real factory (see section 6).

The causes below are likely explanations from looking at the pictures. They are not proven.

## 1. Defects that v1.0 missed (all 3)

![Defects that v1.0 missed](1_v1_missed_defects.jpg)

| Board | What we see | Likely cause |
|---|---|---|
| Test 060 | Small white blob above "Trig" | A close call: 0.615 against a limit of 0.626. The blob is small and white, like the printed text next to it. The other two Arm C seeds reject this board. |
| Val 063 | Blob covering part of "HC-SR04" | It lies on white printed text, so it may look like print. All three seeds, and the U-Net, miss it. |
| Val 086 | Long scratch | Pins point up, which is rare for a defective board (section 6). All three seeds miss it. The U-Net finds part of it. |

These defects are easy for a person to see, so image quality is not the reason.

## 2. Good boards that v1.0 rejected (all 3)

![Good boards that v1.0 rejected](2_v1_rejected_good_boards.jpg)

We see no clear defect on these boards, only small white specks and fibres. The U-Net marks nothing on them. All three have the pins pointing down, like most defective boards (section 6). Test 0676 is a close call (0.630 against 0.626).

## 3. Defects that the U-Net missed

**Test (all 3).** v1.0 rejects all three boards, so none would reach a customer.

![Defects that the U-Net missed on test](3_unet_missed_test.jpg)

**Validation (3 of 4; the fourth is 063, in section 1).** v1.0 rejects these three too.

![Defects that the U-Net missed on validation](4_unet_missed_val.jpg)

| Boards | What we see | Likely cause |
|---|---|---|
| Test 047, val 049, 052, 057 | Missing pins | There is nothing to mark. The gap looks like the normal grey background. On 049 the U-Net marks the solder joint above the gap instead. |
| Test 001 | One bent pin | The pin is thin and looks normal apart from its angle. |
| Test 078 | Burn mark on the silver ring | It is small, and the ring is bright already. |

A large missing part is easy: see test 054 in section 5.

## 4. Good boards that the U-Net marked (4 of the 12 on test)

![Good boards that the U-Net marked](5_unet_marked_good_boards.jpg)

v1.0 passes all 12, so these marks do not reject any board. The four were picked to show different places:

- **0003 and 0236:** bright spots or reflections on the metal part. 0003 is the largest of the 12 marks.
- **0068:** pins, and a shiny spot between "Gnd" and "Echo". The spot looks like solder, so the "good" label may be worth a second look.
- **0453:** a loose fibre on the board edge.

## 5. Correct cases (test)

![Correct cases](6_correct_cases.jpg)

These were picked by hand: one board for each defect type, and one good board for each pin direction. They show what success looks like, not how often it happens. For that, use the summary table.

## 6. A pattern in the photos

We checked which way the pins point in all 1,104 photos:

| | Pins down | Pins up |
|---|---|---|
| Defective boards | 96 | 4 |
| Good boards | 214 | 790 |

So position alone already says a lot about the label. A model could partly learn "this photo looks like the defective group" (position, light, shadows) instead of the defect itself.

**Signs that it may affect v1.0**

- Good boards with pins down get higher scores: the middle (median) test score is 0.017, against 0.001 with pins up.
- All 3 good boards that v1.0 rejected have pins down.

**Signs that v1.0 also sees real defects**

- Among test boards with pins down only, it still finds 19 of 20 defects and rejects 2 of 43 good boards.
- Training flips the photos at random, which makes simple "up or down" learning harder.

We have not proven an effect. A fair next check is to rotate the validation photos by 180 degrees and see if the scores change. Anyone training on pcb1 should know about this pattern.

## Limits

- There are only 21 defective test boards and 20 on validation, so each mistake is one example and not a rule.
- The gallery covers pcb1 only.
- If a board were rejected when *either* model finds something, the saved test results would give 21 of 21 defects found, but 14 of 201 good boards rejected instead of 2. This is an idea for later. It is not v1.0, and it would need new test data to confirm.

## Files

- `phase1_baseline/gallery.py` draws the pictures from the saved scores and masks.
- `phase1_baseline/pin_direction.py` makes `pin_direction.csv`, used in section 6.

Photos: VisA dataset (Zou et al., SPot-the-Difference, ECCV 2022), CC BY 4.0. Outlines and titles were added.
