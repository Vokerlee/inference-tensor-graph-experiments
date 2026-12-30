# Shared filters on a finite feature map

Use the shared 3 by 3 convolution with rates 6, 12 and 18 from
[Huang et al., Figure 4 and Algorithm 1](https://arxiv.org/pdf/1908.09443).
The contract tested here adds stride one, same zero padding, four-bit
weights and two window scales. Shapes are supplied test shapes. No
trained model, segmentation accuracy or physical timing is predicted.

## Predictions fixed before running

- The rate-6 and rate-18 pair embeds nine by nine groups only on
  maps at least 49 on both axes. With no repeated branch outputs
  there are no complete groups on 33 by 33, and at most 36 on
  65 by 65. At most 324 guaranteed saved matrix issues from
  treating complete groups alone on the latter map.
- With two window scales, sharing an identical central product
  between two odd-length requests saves at least 9 and 841 issues
  respectively, with exact original codes. Compare with 8,847 and
  46,671 independent issues after excluding padded products.
- Allow a second gain for one tap per request. A fixed geometric
  assignment should pair every odd request at rates 12 and 18
  with a distinct rate-6 request on both maps. Predict 90 and
  2,522 saved issues respectively. Check the same construction
  unchanged on 33 by 65 (456) and on 72 by 72 (3,600). At 73 by
  73 full assignment to the first branch must fail by count.
- Test geometry independently by augmenting paths. Check every
  selected edge on physical coordinates. Reject any repeated
  request, invalid tap, wrong output against the corresponding
  direct program or larger absolute reconstruction error at any
  changed entry. The second gain is allowed to change final bytes.
  Include a cancellation example where a better local reconstruction
  worsens the output.

All counts are per output-channel panel. A matrix issue takes two
position vectors and one return can update both requests. Exclude
normalization, other branches, port costs and final segmentation.
Stop after this transfer test and control. The original shared
kernel does not imply the quantization or placement rules.
