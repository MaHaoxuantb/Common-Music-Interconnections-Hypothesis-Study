| hypothesis   | test_type              | status        |    n |        p_value | notes                                                  |
|:-------------|:-----------------------|:--------------|-----:|---------------:|:-------------------------------------------------------|
| H1           | correlation            | supported     | 8407 |   3.32258e-38  | r=0.140, p=0.000                                       |
| H2           | correlation            | supported     | 8407 |   1.63487e-07  | r=0.057, p=0.000                                       |
| H3           | correlation            | supported     | 8407 |   1.13889e-15  | r=0.087, p=0.000                                       |
| H4           | correlation            | supported     | 8407 |   1.69439e-32  | r=0.129, p=0.000                                       |
| H5           | correlation            | supported     | 8407 |   2.01962e-05  | r=0.046, p=0.000                                       |
| H6           | correlation            | supported     | 8407 |   1.30662e-46  | r=0.155, p=0.000                                       |
| H7           | correlation            | supported     | 8407 |   1.6626e-27   | r=0.118, p=0.000                                       |
| H8           | directional_regression | supported     | 8407 |   3.37055e-38  | beta_xy=0.141, beta_yx=0.140, r2_xy=0.020, r2_yx=0.023 |
| H9           | directional_regression | not_supported | 8407 |   1.21181e-15  | beta_xy=0.087, beta_yx=0.087, r2_xy=0.008, r2_yx=0.008 |
| H10          | directional_regression | not_supported | 8407 |   3.60794e-27  | beta_xy=0.117, beta_yx=0.117, r2_xy=0.015, r2_yx=0.014 |
| H11          | interaction            | skipped       |    0 | nan            | missing column: resolution                             |
| H12          | directional_regression | not_supported | 8407 |   1.86377e-32  | beta_xy=0.129, beta_yx=0.129, r2_xy=0.017, r2_yx=0.017 |
| H13          | directional_regression | not_supported | 5719 |   5.9387e-30   | beta_xy=0.149, beta_yx=0.150, r2_xy=0.024, r2_yx=0.022 |
| H14          | correlation            | supported     | 8407 |   6.02912e-153 | r=-0.282, p=0.000                                      |
| H15          | correlation            | supported     | 8407 |   8.05785e-100 | r=-0.228, p=0.000                                      |
| H16          | correlation            | supported     | 8407 |   1.86556e-19  | r=-0.098, p=0.000                                      |
| H17          | interaction            | not_supported | 8407 |   0.19196      | interaction_beta=0.015, p=0.192, r2=0.015              |
| H18          | interaction            | not_supported | 8407 |   0.0659233    | interaction_beta=0.020, p=0.066, r2=0.017              |
| H19          | anova_interaction      | not_supported | 8407 |   0.391472     | anova_p=0.391                                          |
| H20          | mediation_bootstrap    | supported     | 8407 | nan            | a=0.074, b=0.122, indirect=0.009, ci=[0.006, 0.012]    |
| H21          | interaction            | not_supported | 8407 |   0.930141     | interaction_beta=-0.001, p=0.930, r2=0.021             |
| H22          | factor_analysis        | not_supported | 8407 | nan            | low_pos_factor=factor_2                                |
| H23          | factor_analysis        | not_supported | 8407 | nan            | high_pos_factor=factor_3                               |
| H24          | factor_analysis        | not_supported | 8407 | nan            | negative_factor=factor_1                               |
| H25          | factor_analysis        | supported     | 8407 | nan            | solemnity_max_loading=0.036                            |
| H26          | regression             | supported     | 8407 | nan            | beta_ja=0.143, beta_tender=0.135, r2=0.036             |
| H27          | interaction            | supported     | 8407 |   0.000798736  | interaction_beta=-0.060, p=0.001, r2=0.077             |
| H28          | beta_comparison        | supported     | 8407 | nan            | solemnity_beta=0.118, mean_other_beta=0.120            |