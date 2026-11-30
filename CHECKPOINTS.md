# Checkpoints, per paper result

Which checkpoint of which training config feeds each result, with its sha256 (from the run records; `eval/INPUTS.toml` and
`sim2sim/muscle/INPUTS.toml` carry the same values). The checkpoint files themselves are not distributed with this release.

| config (`training_configs/`) | checkpoint | sha256 | result |
|---|---|---|---|
| `oneclip/imitation_oneclip_01_kit8_s2.toml` | the passing policy (its record's checkpoint) | `b599e879222fee32a8c13543e7b91415ba42989188f67954757d9e7ccc9ce974` | Supplementary Table S8 (tracking, time to complete) |
| `oneclip/imitation_oneclip_02_kit11_s2.toml` | the passing policy (its record's checkpoint) | `0ab757f97bd11c6454ea2fd1e902747346408c80baf399c0f31e46cd39d2c879` | Supplementary Table S8 (tracking, time to complete) |
| `oneclip/imitation_oneclip_03_kit9_s2.toml` | the passing policy (its record's checkpoint) | `d132460d0dd690675140d57bf410ebafcd7ceb3f4a25a96e634fc8bea6f0ab9d` | Supplementary Table S8 (tracking, time to complete) |
| `oneclip/imitation_oneclip_04_kit205_s2.toml` | the passing policy (its record's checkpoint) | `8a96fabd02bdc4a3b5d9cf6b5bb00f4a782e60d513f27b11dbb68964e8653e50` | Supplementary Table S8 (tracking, time to complete) |
| `oneclip/imitation_oneclip_05_kit348_s2.toml` | the passing policy (its record's checkpoint) | `7310adbc65ec54aecf43ac88db49cba2fc4be8803a85057037eb80b46ea3493e` | Supplementary Table S8 (tracking, time to complete) |
| `oneclip/imitation_oneclip_06_kit424_s2.toml` | the passing policy (its record's checkpoint) | `20f56e10fa52eecbfd6ccf1d904519dd6ae9327c5ad5b87374890585d3dc610d` | Supplementary Table S8 (tracking, time to complete) |
| `oneclip/imitation_oneclip_08_jumpinplace_s2.toml` | the passing policy (its record's checkpoint) | `a53763d032c1c5b59144c30bca43e97e601f3c698be9269a95e81b8b38d93496` | Supplementary Table S8 (tracking, time to complete) |
| `oneclip/imitation_oneclip_11_punchboxing_s2.toml` | the passing policy (its record's checkpoint) | `f66c9a7b6071fd248ad66d3ec6299e4dccdf90e51ab3f1607afe5d735f0e0b10` | Supplementary Table S8 (tracking, time to complete) |
| `oneclip/imitation_oneclip_15_crouchwalk_s2.toml` | the passing policy (its record's checkpoint) | `a52b3eb6dbaed7c803542a06ad755fee22efac433cf9a6820eca37bb183adb9e` | Supplementary Table S8 (tracking, time to complete) |
| `oneclip/imitation_oneclip_17_walksideways_s2.toml` | the passing policy (its record's checkpoint) | `5a8ba37b904b96ba81960da4496df5a1b256a561a9f2732465421eecfdbeada1` | Supplementary Table S8 (tracking, time to complete) |
| `oneclip/imitation_oneclip_21_dancejump_s2.toml` | the passing policy (its record's checkpoint) | `6cac9a29a011b9894d0e4092ff5bf168b468212121cdd783979a5b948d1b56b4` | Supplementary Table S8 (tracking, time to complete) |
| `oneclip/imitation_oneclip_22_pickup_s2.toml` | the passing policy (its record's checkpoint) | `f66a107234dab0960e96f35a832b641abe28720e779839a763d8ea19d96e09ee` | Supplementary Table S8 (tracking, time to complete) |
| `oneclip/imitation_oneclip_25_kit291wave_s2.toml` | the passing policy (its record's checkpoint) | `416fa6d4118d2eb19ce33c7dee9dd811176d999537e0e2daffdde2b7e40b5440` | Supplementary Table S8 (tracking, time to complete) |
| `oneclip/imitation_oneclip_26_kit3wave_s2.toml` | the passing policy (its record's checkpoint) | `c6396cfd72770e71e9746fb1d7a5e89a01b4be0bb85c96a5df9ab3172afb5b31` | Supplementary Table S8 (tracking, time to complete) |
| `specialists/imitation_specialist_dance_s3.toml` | the specialist | `fc9b6c1c646a68487bf04086ffe63752a9c69ef5e1cbb16f63e9211860efc8a7` | Supplementary Table S12, Fig. 2 |
| `specialists/imitation_specialist_pickup_s3.toml` | the specialist | `16680a7968f6c34c57bc78a593f8aee13ca0152e9a82c21d57166fcadad34333` | Supplementary Table S12, Fig. 2 |
| `specialists/imitation_specialist_handstand_s3.toml` | the specialist | `034110bf362b4d5d02c91b3b7c61601e9318a4d59d389832ad41ffe80e001e78` | Supplementary Table S12, Fig. 2 |
| `specialists/imitation_kick360_k356_s1.toml` | the specialist | `e01938bbfd43e1c63e1b4d6366b0df745ac4c44312c30620c7af9306f83a7c69` | Supplementary Table S12, Fig. 2 |
| `imitation_kit/imitation_kit_v9b_s2.toml` | epoch 1,080, EMA | `001c33eb3e573e9d683a73b28bbcb85ced5fa27f2a5f026b85e6d5c26120da17` | Table 2's protocol, Fig. 2c, Supplementary Table S12 |
| `imitation_kit/imitation_kit_v9b_s3.toml` | epoch 1,080, EMA | `82e171b061b18c1e013c460c3dc1d194890724c11d67bd6cc75c5e5d72b73e8f` | Table 2's protocol, Fig. 2c, Supplementary Table S12 |
| `imitation_kit/imitation_kit_v9b_s4.toml` | epoch 1,080, EMA | `5e8c5d452bb5bb0206f02a927b50c2475d50810d334fe52c6a3e9c0afd4a7f77` | Table 2's protocol, Fig. 2c, Supplementary Table S12 |
| `imitation_kit/imitation_kit_r14_s2.toml` | epoch 1,320, EMA | `143fa9f81d11e4e63fb29947457b99c59b587be4e154949437e9bd5382ee2565` | 93.5 % (abstract, Results); the sim2sim policy (Table S13) |
| `imitation_kit/imitation_kit_r14_s2.toml` | epoch 1,500, EMA | `7b5c95bdfabdcb189a53687757b71bbf32a9d7b465bc1c9a2964d0c7ac60127e` | the same run at its end |
| `jump/imitation_jump_r7_elastic_s3.toml` | epoch 1,050, EMA | `794b4e6abd9d7c1a474983530af00c8a1a178be2fbc0832fb17ff2b3ffe47bff` | the tracked jump (0.338 m, 171 J) |
| `jump/imitation_jump_r7_rigid_s3.toml` | epoch 1,050, EMA | `49752fc3b29a38871daf833542edee0dcb80d2c9d9628cd66fe031b7ef09e724` | the tracked jump (0.296 m) |
| `jump/imitation_jump_r18_elastic_d1.toml` | fullbody_sapo_ep0411_ema (the run's best) | `56bffaaf790be7f5aa1b6b7fc8d0480bef1705aa41539bd8adbcbe74041015cc` | the jump for height (Note 11's table) |
| `jump/imitation_jump_r18_elastic_d2.toml` | fullbody_sapo_ep0452_ema (the run's best) | `8a336b91f6f2a38d7c8bf22738b75817eeb018723ea88e0413e733d923bd6baf` | the jump for height (Note 11's table; abstract, Fig. 5c) |
| `jump/imitation_jump_r18_elastic_d3.toml` | fullbody_sapo_ep0446_ema (the run's best) | `9a430cb1691f5a07ae3c8cfd78b7d57a35fab250da8ec2653c43abce7cae657c` | the jump for height (Note 11's table) |
| `jump/imitation_jump_r18_rigid_d1.toml` | fullbody_sapo_ep0356_ema (the run's best) | `e093224226839bb5a51591d479910956cf2025f35d518afc3926139e4098176a` | the jump for height (Note 11's table) |
| `jump/imitation_jump_r18_rigid_d2.toml` | fullbody_sapo_ep0302_ema (the run's best) | `302fc829dc07b9f925e98111c31a52b845def47e0ab304fce535d916a44d8ab0` | the jump for height (Note 11's table; abstract, Fig. 5c) |
| `jump/imitation_jump_r18_rigid_d3.toml` | fullbody_sapo_ep0298_ema (the run's best) | `8697714e7437a560321e01f470839e0f9eb5bdc096ec1b78a0007fbb723cfeec` | the jump for height (Note 11's table) |
| `walk/walk_x016p1_s4.toml` | the evaluated epoch, EMA | `3510b88535acbd5d96b064dbf04521d9053df1a23a41d338b75818f398908518` | the kept walk (Fig. 4, predictive table) |
| `walk/walk_r8_rigid_s4.toml` | the evaluated epoch, EMA | `b8f549d0f239be9481b8491d073624fca74917fdd0551475f7f94491705fd13b` | the rigid-tendon walk |
| `sprint/sprint_r17_s1.toml` | the evaluated epoch, EMA | `bdeded110ca285a8489bde2c6751f97e9dc6829286aeb2e5efddd1d84250da53` | the sprint, 7.22 m/s (abstract, Fig. 5b) |
| `sprint/sprint_r17rigid_s1.toml` | the evaluated epoch, EMA | `21ce35eea38b6d20a05f948105e6f37936fc069047776a9d70fc628789fae99f` | the rigid sprint, 5.61 m/s |
| `sprint/sprint_r17_s2.toml` | the evaluated epoch, EMA | `d2b192cd0bf51f60661fc446f70793e99a718a3d489bccdb727de3a8e0a8447d` | the second seed, 7.23 m/s |
| `sprint/sprint_r17rigid_s2.toml` | the evaluated epoch, EMA | `725d67bece1c9e204bf1a129ab9f11c00426f1a549d75cca79f8fa50730fa16e` | the second rigid seed, 5.79 m/s |
| `sprint/run_gcot_v5p00_cur_s5.toml` | the evaluated epoch, EMA | `d1e471cd9ac47e226dbe652639056223ce4c7869e9ba18c9a34a3709d23565a7` | effort-gated running, 4.86 m/s |
| `sprint/run_gcot_v3p00_cur_s5.toml` | fullbody_sapo_ep3450.pt (EMA, mean action) | `e9e669d5110f1b6bc7e81e5c6150cf7ee6f57b3e13040870a44010a68d2d8d73` | effort-gated running commanded to 3.0 m/s, 2.92 m/s (Supplementary Note 10, Fig. S6) |
| `sprint/run_gcot_v4p00_cur_s5.toml` | fullbody_sapo_ep4900.pt (EMA, mean action) | `cb026a0d61c98c6e979fe75d6fd49bd23e2b3d51f905ce76ed1665f1f5f29253` | effort-gated running commanded to 4.0 m/s, 3.97 m/s (Supplementary Note 10, Fig. S6) |
| `g1/g1_sapo_s42.toml` | the crossing EMA policy | `fe098706d2b847ce2955119b5e27cfb18951b6154ceb7351d2fe2d90a7a651f2` | Table S4 (sim2sim/g1/README.md) |
| `sprint/sprint_a01_s3.toml` | fullbody_sapo_ep5000.pt | `b86fd7eba4ca77c24106486cf22e9524e2f13617db6a08ad1742da38c4d15247` | Fig. S7's open diamond (A01) |
| `sprint/sprint_r5b_cap_v2p5_s3.toml` | fullbody_sapo_ep5000.pt | `f89d284a4612d777e61de1a6fbf219e4e95491ea9e9665138c0c8b9b68ed9e60` | Fig. S7 (R5B, 2.5 m/s cap) |
| `sprint/sprint_r5b_cap_v3p75_s3.toml` | fullbody_sapo_ep5000.pt | `a51c6db4aa5728d60f15c3a785f8eea7196dd1eba3c2470813e45eab637db9a0` | Fig. S7 (R5B, 3.75 m/s cap) |
| `sprint/sprint_r5b_cap_v5p0_s3.toml` | fullbody_sapo_ep5000.pt | `3ef3f5428b917612d762b3cb98744f90863a9e5bbe2cd73796030419a793e462` | Fig. S7 (R5B, 5.0 m/s cap) |
| `sprint/sprint_r5e1_cap_v2p5_s3.toml` | fullbody_sapo_ep5000.pt (EMA, mean action) | `36c15df9990063b07d843a93dcdf34e9cf7443ac55ca5f69b7b9e868ed63d9cd` | Fig. S7 and Supplementary Note 10 (R5E1, activation weight 1.0, 2.5 m/s cap) |
| `sprint/sprint_r5e1_cap_v3p75_s3.toml` | fullbody_sapo_ep5000.pt (EMA, mean action) | `ab2c2408d873a5b0fcecc403cd0f8d3c94d5c1ffbded411ff8401c5f473df8c3` | Fig. S7 and Supplementary Note 10 (R5E1, activation weight 1.0, 3.75 m/s cap) |
| `sprint/sprint_r5e1_cap_v5p0_s3.toml` | fullbody_sapo_ep5000.pt (EMA, mean action) | `cb4021fa8655ad5e6bdbd6f16f0aec95f888ed7ace6bddb1d3b5edef5a6c182b` | Fig. S7 and Supplementary Note 10 (R5E1, activation weight 1.0, 5.0 m/s cap) |
| `sprint/sprint_r5e_cap_v2p5_s3.toml` | fullbody_sapo_ep5000.pt (EMA, mean action) | `a46c8cd71200134aa0e8d4d495d4f1b4fc036aecf9c085729288ea77af06f3e7` | Fig. S7 and Supplementary Note 10 (R5E, activation weight 4.9, 2.5 m/s cap) |
| `sprint/sprint_r5e_cap_v3p75_s3.toml` | fullbody_sapo_ep5000.pt (EMA, mean action) | `e3fd365691b9c4b5d1105c77741dc02e0ba7a7ccaf3f19d0b5ec060a553d0fbf` | Fig. S7 and Supplementary Note 10 (R5E, activation weight 4.9, 3.75 m/s cap) |
| `sprint/sprint_r5e_cap_v5p0_s3.toml` | fullbody_sapo_ep5000.pt (EMA, mean action) | `20cc1c20497a4196fdc5897845b2ee8c71a1939cd4d2228f35276641c1d60b7a` | Fig. S7 and Supplementary Note 10 (R5E, activation weight 4.9, 5.0 m/s cap) |
| `imitation_kit/imitation_kit_r6_rigid_s2.toml` | epoch 1,080, EMA | `42826b071412ffaa1d1c1dbd93b94656942ea9adcff3d978c66a3e808d2941fb` | the parent of the R7 rigid fine-tune (Supplementary Note 11) |
| `imitation_kit/imitation_kit_geyer_s2.toml` | epoch 1,080, EMA | `cf9d31ba3285ce470a2ee6e2cca742b98c5d4b88b012520cc3aadb1aec6734ca` | Supplementary Note 12 (generalist imitation with the law of Geyer and Herr) |
| `imitation_kit/imitation_kit_geyer_s3.toml` | epoch 1,080, EMA | `d88db4c1f3e3928f577ac96aecfbee3facb9350c53c05d7750b4598f0d9800c1` | Supplementary Note 12 (generalist imitation with the law of Geyer and Herr) |
| `imitation_kit/imitation_kit_geyer_s4.toml` | epoch 1,080, EMA | `ca6ee04b269de66ad900980e037079a5b5cc7a15a728ce96f7d76f1ac6c062a6` | Supplementary Note 12 (generalist imitation with the law of Geyer and Herr) |
| `jump/imitation_jump_r18_rigid_rs.toml` | fullbody_sapo_ep0328_ema | `1f5986a3359e130037ec4c41c78cff341dd8817603a22d89c721b97f10f2ed5a` | the matched-scale control |
| `g1/g1_sapo_s43.toml` | the crossing EMA policy | `2343c99766ecc0ea520a7b23b6cafe73db5f35fa3d20b5cdb91b335b7b05a1f2` | Table S4, Table S9's G1 rows |
| `g1/g1_ppo_a1c_s42.toml` | first_pass.pt | `95ef74ac979011cba3336e891b2b166c12c7117e4cfadd97ca7ea0bf9833c245` | Table S9's G1 rows (A1c) |
| `g1/g1_ppo_a1c_s43.toml` | first_pass.pt | `8b6e1b959d03c8d168fee28db448fbd373690baea2bdf870192a7a64d96b56c7` | Table S9's G1 rows (A1c) |
| `g1/g1_ppo_a1c_s44.toml` | first_pass.pt | `0fcb4b32522c719c91de0f0df223ed423e7bce3db322e8498966464ae873cc13` | Table S9's G1 rows (A1c) |
| `g1/g1_ppo_a1all_s42.toml` | first_pass.pt | `b500064a0510c6ea0e25ff3dbd0778a30b1d5a6da41548f122f67d5c850eb12d` | Table S9's G1 rows (A1all) |
| `g1/g1_ppo_a1all_s43.toml` | first_pass.pt | `57ef11dbdbb7b7a5cce3d3084499fd0e26dbe8d71432e5854c8e1028c62abf61` | Table S9's G1 rows (A1all) |
| `g1/g1_ppo_a1all_s44.toml` | first_pass.pt | `65f0afb1df4c0279e9c6c8b93efd2b901ab95be45d82c7ed6f8a60702709cc1c` | Table S9's G1 rows (A1all) |
| `walk_ablation/walk_ua_wact1_v0p73_s3.toml` | fullbody_sapo_ep2000.pt | `565fcafd28c1ce5ca850d449630db516569bded9534c3844088a5e15bfdffacb` | Fig. S8 (activation weight 1) |
| `walk_ablation/walk_ua_wact1_v0p73_s4.toml` | fullbody_sapo_ep2000.pt | `76b8698a22f938fc550a4c0d3d9af3de82d7e4453a05ca6c148a874ac74c23dd` | Fig. S8 (activation weight 1) |
| `walk_ablation/walk_ua_wact1_v1p23_s3.toml` | fullbody_sapo_ep2000.pt | `eb0bd29fdf9327804e4b9bff46961362f4283671c449b13e818a22e0a73350f9` | Fig. S8 (activation weight 1) |
| `walk_ablation/walk_ua_wact1_v1p23_s4.toml` | fullbody_sapo_ep2000.pt | `5ebaaa51dd2de5d7be3b8e7773e737c965d60bb8d695057f6c8fed5dd63b1bf8` | Fig. S8 (activation weight 1) |
| `walk_ablation/walk_ua_wact1_v1p73_s3.toml` | fullbody_sapo_ep2000.pt | `ff637c797263a400c5f1e35a72a86cd4e3944da8ffac8c141138d4444d548168` | Fig. S8 (activation weight 1) |
| `walk_ablation/walk_ua_wact1_v1p73_s4.toml` | fullbody_sapo_ep2000.pt | `1f68f2c854a24b62c5f0d2f36ab6e2de155a726294a531ce13f507ce61c718fa` | Fig. S8 (activation weight 1) |
| `cot/cot_pcot_v0p73_s3.toml` | fullbody_sapo_ep2000.pt | `04b5832eb9a594fbbb6542ddf54b847088bc436b90b19f79b2e0634c1814a66c` | Fig. 3a (PCOT_walk_v0p73_x016_s3) |
| `cot/cot_pcot_v0p73_s4.toml` | fullbody_sapo_ep2000.pt | `db25a2e8bf4e142338fd44ca797f300247d9d1bc12bb8c45199659c5d1502dee` | Fig. 3a (PCOT_walk_v0p73_x016_s4) |
| `cot/cot_pcot_v0p73_s5.toml` | fullbody_sapo_ep2000.pt | `32000598bca8055b62802475519ecc3643a85a74dfbdde1c5320b04e21ac40d0` | Fig. 3a (PCOT_walk_v0p73_x016_s5) |
| `cot/cot_pcot_v0p83_s3.toml` | fullbody_sapo_ep2000.pt | `cef2f5656c235b53334f4bc4f107072dd310016f9d039346ceee078441e10210` | Fig. 3a (PCOT_walk_v0p83_x016_s3) |
| `cot/cot_pcot_v0p83_s4.toml` | fullbody_sapo_ep2000.pt | `c4de590320c12c7034e70d86ab21c5efdfe7241fe83e4179a5370a234ba7e817` | Fig. 3a (PCOT_walk_v0p83_x016_s4) |
| `cot/cot_pcot_v0p83_s5.toml` | fullbody_sapo_ep2000.pt | `de54cc0ddabc99390fe1fa3643b5971ab12f030e96c8b5bd24ba296964ba1d43` | Fig. 3a (PCOT_walk_v0p83_x016_s5) |
| `cot/cot_pcot_v0p93_s3.toml` | fullbody_sapo_ep2000.pt | `57a925f1fc95bd9812397d89a5a47f535fc9eb9f49ab3a5549053bed85ef2bee` | Fig. 3a (PCOT_walk_v0p93_x016_s3) |
| `cot/cot_pcot_v0p93_s4.toml` | fullbody_sapo_ep2000.pt | `77a0c056d1f3ffcaf45c1a25a7f2d8fe87c551e096bd285bda79175e1883e06f` | Fig. 3a (PCOT_walk_v0p93_x016_s4) |
| `cot/cot_pcot_v0p93_s5.toml` | fullbody_sapo_ep2000.pt | `4de2af86559fdf5ce4610f30e8fc218a740adc1c7f60babe784a4494f3a62741` | Fig. 3a (PCOT_walk_v0p93_x016_s5) |
| `cot/cot_pcot_v1p03_s3.toml` | fullbody_sapo_ep2000.pt | `1b82a14bf2b88bbffabfb1ea112ff459091826e2d7fc2d5fcdae324f57f3723d` | Fig. 3a (PCOT_walk_v1p03_x016_s3) |
| `cot/cot_pcot_v1p03_s4.toml` | fullbody_sapo_ep2000.pt | `ac643cb59274b17b10c4467d044585b31d8baa76e695dae505667adca87e1ccd` | Fig. 3a (PCOT_walk_v1p03_x016_s4) |
| `cot/cot_pcot_v1p03_s5.toml` | fullbody_sapo_ep2000.pt | `93b2f5059a3cbcbaf7c1fc839dad254a8126b137c72dd9dc58708f2750ad1813` | Fig. 3a (PCOT_walk_v1p03_x016_s5) |
| `cot/cot_pcot_v1p13_s3.toml` | fullbody_sapo_ep2000.pt | `94c0dfc536e1e46a9594ec4dd7ea7585a6185861debc159eb7ec629ad684afbe` | Fig. 3a (PCOT_walk_v1p13_x016_s3) |
| `cot/cot_pcot_v1p13_s4.toml` | fullbody_sapo_ep2000.pt | `74e3a2f67e2d0bb205e9aa5301c79da4647ae697894bcd2a744150eeb4d7b9bb` | Fig. 3a (PCOT_walk_v1p13_x016_s4) |
| `cot/cot_pcot_v1p13_s5.toml` | fullbody_sapo_ep2000.pt | `0316e7c20132da8d9e628090bb5f04e835316d054a4fdbbec3916efb40567fba` | Fig. 3a (PCOT_walk_v1p13_x016_s5) |
| `cot/cot_pcot_v1p23_s3.toml` | fullbody_sapo_ep2000.pt | `221cb99f5ffa923f7dd902f1d52d3ac76cfbeeeca766c80ee9379c1aac0ec2e2` | Fig. 3a (PCOT_walk_v1p23_x016_s3) |
| `cot/cot_pcot_v1p23_s4.toml` | fullbody_sapo_ep2000.pt | `22db8ce7af062a6dc59c5b392b6c73be26f32cd996a9b0315310df98f3c8e69d` | Fig. 3a (PCOT_walk_v1p23_x016_s4) |
| `cot/cot_pcot_v1p23_s5.toml` | fullbody_sapo_ep2000.pt | `f716cd669c390ecb510dafa5c825a7d26e15ce7e86d2819f811d6c87e61802ca` | Fig. 3a (PCOT_walk_v1p23_x016_s5) |
| `cot/cot_pcot_v1p33_s3.toml` | fullbody_sapo_ep2000.pt | `c9cf2becd82c047b8037063b4468e19de222227f445819cfbcf59e5ef582d176` | Fig. 3a (PCOT_walk_v1p33_x016_s3) |
| `cot/cot_pcot_v1p33_s4.toml` | fullbody_sapo_ep2000.pt | `210c3ff119ad4e8da8b09439f9ac2cd9bc66e5f4272a66f4c1f49f5c190b2093` | Fig. 3a (PCOT_walk_v1p33_x016_s4) |
| `cot/cot_pcot_v1p33_s5.toml` | fullbody_sapo_ep2000.pt | `4682a893685862af984b48b58183f41a23439a5e920854fe47b148778fb082b1` | Fig. 3a (PCOT_walk_v1p33_x016_s5) |
| `cot/cot_pcot_v1p43_s3.toml` | fullbody_sapo_ep2000.pt | `82252b1b74bbfa7fea040b9d3be86fdb3a3709ee99d1d1c9f33df9e8be3eb91d` | Fig. 3a (PCOT_walk_v1p43_x016_s3) |
| `cot/cot_pcot_v1p43_s4.toml` | fullbody_sapo_ep2000.pt | `775d5855f20ea9ab95a082f16c8fe3154c04b4ab3e62ba8e0e27b874374c7721` | Fig. 3a (PCOT_walk_v1p43_x016_s4) |
| `cot/cot_pcot_v1p43_s5.toml` | fullbody_sapo_ep2000.pt | `5812e36c7a9fa4f641edf641439a012b957b847328e65398236f8a9440f1fdfd` | Fig. 3a (PCOT_walk_v1p43_x016_s5) |
| `cot/cot_pcot_v1p53_s3.toml` | fullbody_sapo_ep2000.pt | `c5e8301e7d6dc2192a16b3d52a3c26804fa154561f89549a224302794fe4ab2b` | Fig. 3a (PCOT_walk_v1p53_x016_s3) |
| `cot/cot_pcot_v1p53_s4.toml` | fullbody_sapo_ep2000.pt | `6710bf5596463a0a5e6d30627bd858b03d66326be324eb10e19bfecb33b1a3a1` | Fig. 3a (PCOT_walk_v1p53_x016_s4) |
| `cot/cot_pcot_v1p53_s5.toml` | fullbody_sapo_ep2000.pt | `94a26fa7ec6331679770264e0a2b6b7d685350189f4cf159f4a9a93aa37da486` | Fig. 3a (PCOT_walk_v1p53_x016_s5) |
| `cot/cot_pcot_v1p53_s6.toml` | fullbody_sapo_ep2000.pt | `aa22269c0ba5a22814175a38f90cae21e5677b41cbd68351d5755d91c3e71abf` | Fig. 3a (PCOT_walk_v1p53_x016_s6) |
| `cot/cot_pcot_v1p53_s7.toml` | fullbody_sapo_ep2000.pt | `898497e121357ca71a0007344b660eb5c3de430524e2a722a4e42bb68d94f0fc` | Fig. 3a (PCOT_walk_v1p53_x016_s7) |
| `cot/cot_pcot_v1p63_s3.toml` | fullbody_sapo_ep2000.pt | `f85570a1a10631d25317656834815c6a9f65e327198c9fbdf027b2fb9076a731` | Fig. 3a (PCOT_walk_v1p63_x016_s3) |
| `cot/cot_pcot_v1p63_s4.toml` | fullbody_sapo_ep2000.pt | `ccd9ef4f0efbee61dbb9539a7f485367f42451cd394af578bfde755263e0039a` | Fig. 3a (PCOT_walk_v1p63_x016_s4) |
| `cot/cot_pcot_v1p63_s5.toml` | fullbody_sapo_ep2000.pt | `c49dde22bea9d55888afa6c0d964eb69be09c3a966eb98d967ec1e8f9346cd38` | Fig. 3a (PCOT_walk_v1p63_x016_s5) |
| `cot/cot_pcot_v1p63_s6.toml` | fullbody_sapo_ep2000.pt | `1f76129c76ff4086a1502173529a80d10cccf944a4bc53b4ab4833c2cb52e135` | Fig. 3a (PCOT_walk_v1p63_x016_s6) |
| `cot/cot_pcot_v1p63_s7.toml` | fullbody_sapo_ep2000.pt | `d6cf8964eb821fb6067b2da4062f4314637801d92f6dd229c4c889c3126a7e53` | Fig. 3a (PCOT_walk_v1p63_x016_s7) |
| `cot/cot_pcot_v1p73_cur_s3.toml` | fullbody_sapo_ep2000.pt | `c939091fd7edd6052bf0784da7cc478fa4842b841300e9b1a79fee89888ebe64` | Fig. 3a (PCOT_walk_v1p73_cur_x016_s3) |
| `cot/cot_pcot_v1p73_cur_s4.toml` | fullbody_sapo_ep2000.pt | `429560fc995314d286a468a1b43544714ca14aa0039c3cf292c53b8418170ea6` | Fig. 3a (PCOT_walk_v1p73_cur_x016_s4) |
| `cot/cot_pcot_v1p73_cur_s5.toml` | fullbody_sapo_ep2000.pt | `49f17382ccf81158f0ac552993c0748a3c09354fd68eff39204dd616ac44d72e` | Fig. 3a (PCOT_walk_v1p73_cur_x016_s5) |
| `cot/cot_pcot_v1p73_cur_s6.toml` | fullbody_sapo_ep2000.pt | `fa700c0561ecb51a62c006b386a974f8376eab7741ea07717cc9d14dbdb41181` | Fig. 3a (PCOT_walk_v1p73_cur_x016_s6) |
| `cot/cot_pcot_v1p73_cur_s7.toml` | fullbody_sapo_ep2000.pt | `782c8d7c979abe6db16165930457535af3f6229f003f9c67dee3f626dd86f687` | Fig. 3a (PCOT_walk_v1p73_cur_x016_s7) |
| `cot/cot_pcot_v1p73_s3.toml` | fullbody_sapo_ep2000.pt | `c9958773298726399bc175fded80fefd552152d3f1f3433341120efffc049404` | Fig. 3a (PCOT_walk_v1p73_x016_s3) |
| `cot/cot_pcot_v1p73_s4.toml` | fullbody_sapo_ep2000.pt | `bfdc9c6f1f1517dc3ac955578b86c066200f98a7f72d8b52b45ada6b1600ffcf` | Fig. 3a (PCOT_walk_v1p73_x016_s4) |
| `cot/cot_pcot_v1p73_s5.toml` | fullbody_sapo_ep2000.pt | `078fd265d84ae7d2db8f8173f4e6746f0e742011279101a7207adda3ab891f7a` | Fig. 3a (PCOT_walk_v1p73_x016_s5) |
| `cot/cot_pcot_v1p73_s6.toml` | fullbody_sapo_ep2000.pt | `a1d9ae6692b6df1e33da1a3eeb067d646a599b786f2187676b45eb1409516bdf` | Fig. 3a (PCOT_walk_v1p73_x016_s6) |
| `cot/cot_pcot_v1p73_s7.toml` | fullbody_sapo_ep2000.pt | `ceadca60887bad315b58207e6259577a844cee1e36bf899e11057d52e18a96c0` | Fig. 3a (PCOT_walk_v1p73_x016_s7) |
| `cot/cot_pcot_v1p83_cur_s3.toml` | fullbody_sapo_ep2000.pt | `4c830a79de33cf019c7f0381c01265bb2ae5937fee52cf0bdd52ad3439a2d2a5` | Fig. 3a (PCOT_walk_v1p83_cur_x016_s3) |
| `cot/cot_pcot_v1p83_cur_s4.toml` | fullbody_sapo_ep2000.pt | `b6fd95558f3998ac071586628d2f46ee4a75fb14249ecd037d9d3521de1e885f` | Fig. 3a (PCOT_walk_v1p83_cur_x016_s4) |
| `cot/cot_pcot_v1p83_cur_s5.toml` | fullbody_sapo_ep2000.pt | `ef51a2be969280ac662da2c34cd19434aba5d53f129c2f0b559e7a1de1b2bee5` | Fig. 3a (PCOT_walk_v1p83_cur_x016_s5) |
| `cot/cot_pcot_v1p83_cur_s6.toml` | fullbody_sapo_ep2000.pt | `701336351e985aa35cf81fe39b73bfb7f3aaf7fbe0877592317f110be0043fbe` | Fig. 3a (PCOT_walk_v1p83_cur_x016_s6) |
| `cot/cot_pcot_v1p83_cur_s7.toml` | fullbody_sapo_ep2000.pt | `3e68d0ceb3e7d02f580ed74fe38f792a82744e6c62240c6045aa51ee8275ee37` | Fig. 3a (PCOT_walk_v1p83_cur_x016_s7) |
| `cot/cot_pcot_v1p93_cur_s3.toml` | fullbody_sapo_ep2000.pt | `b4780acc3438351cd478a257732330622e7225cc706ec78ec52019f4c2175ce3` | Fig. 3a (PCOT_walk_v1p93_cur_x016_s3) |
| `cot/cot_pcot_v1p93_cur_s4.toml` | fullbody_sapo_ep2000.pt | `7d99d3e9888f692686d37c43dae6b54e9d35d9815c8e1b179e1de735fa61b887` | Fig. 3a (PCOT_walk_v1p93_cur_x016_s4) |
| `cot/cot_pcot_v1p93_cur_s5.toml` | fullbody_sapo_ep2000.pt | `c6d88a160de9495f4e50b1e7531cd529ef6bf6bdf7153816a5877360e991f4e1` | Fig. 3a (PCOT_walk_v1p93_cur_x016_s5) |
| `cot/cot_pcot_v1p93_cur_s6.toml` | fullbody_sapo_ep2000.pt | `2200fa8069b01fdf7abba94f98c65760ca4f2eb1ce99f88c8e01c624f9130b52` | Fig. 3a (PCOT_walk_v1p93_cur_x016_s6) |
| `cot/cot_pcot_v1p93_cur_s7.toml` | fullbody_sapo_ep2000.pt | `f61cade385833cab92f2c19c76e82f09eaeb16f5f7d830950e36eb8e15876769` | Fig. 3a (PCOT_walk_v1p93_cur_x016_s7) |
| `cot/cot_pcot_v2p03_cur_s3.toml` | fullbody_sapo_ep2050.pt | `d331eebea2ceeedf5b74f782168a15a19fe1fb6db893e5843619f9db2401ecf4` | Fig. 3a (PCOT_walk_v2p03_cur_x016_s3) |
| `cot/cot_pcot_v2p03_cur_s4.toml` | fullbody_sapo_ep2050.pt | `87ea91fe6a49b454d6ad291c8f3ef431ac24917afa51db288abb1c9785d040a6` | Fig. 3a (PCOT_walk_v2p03_cur_x016_s4) |
| `cot/cot_pcot_v2p03_cur_s5.toml` | fullbody_sapo_ep2050.pt | `fabd8547d80ac2e90829ba02003fcce044aec38c0e4a7f545998568518e91681` | Fig. 3a (PCOT_walk_v2p03_cur_x016_s5) |
| `cot/cot_pcot_v2p03_cur_s6.toml` | fullbody_sapo_ep2050.pt | `27c132c7e4197ba3964fdb98a6ec335410e37b2f79ff9f5b24d749c45fb9877b` | Fig. 3a (PCOT_walk_v2p03_cur_x016_s6) |
| `cot/cot_pcot_v2p13_cur_s3.toml` | fullbody_sapo_ep2193.pt | `ea3e0f3c00e54235d897c19081e4be188c4a434158454655862244bf548eec6c` | Fig. 3a (PCOT_walk_v2p13_cur_x016_s3) |
| `cot/cot_pcot_v2p13_cur_s4.toml` | fullbody_sapo_ep2193.pt | `a6ccc9ed9d2697b6c79c993deacc0ad84474dd9c9ef0cb1326731482d8c1eb3a` | Fig. 3a (PCOT_walk_v2p13_cur_x016_s4) |
| `cot/cot_pcot_v2p13_cur_s5.toml` | fullbody_sapo_ep2193.pt | `8bec3048a07e00d1ba62064fa62d3b67be791e0c79afed90d58e77c096d56a0c` | Fig. 3a (PCOT_walk_v2p13_cur_x016_s5) |
| `cot/cot_pcot_v2p23_cur_s3.toml` | fullbody_sapo_ep2346.pt | `19d97f2252419b2b933f99f2170cfb856e1d985da2065aa7a117253085d0a8e8` | Fig. 3a (PCOT_walk_v2p23_cur_x016_s3) |
| `cot/cot_pcot_v2p23_cur_s4.toml` | fullbody_sapo_ep2346.pt | `870262b4cbbdc12e667b8e85291ab76ed53670dc5b02100fa7c39905bcb0b085` | Fig. 3a (PCOT_walk_v2p23_cur_x016_s4) |
| `cot/cot_pcot_v2p23_cur_s5.toml` | fullbody_sapo_ep2346.pt | `08b38e3a67120471c5eeb7a85b66cdf8b8247d65aae06bf00bd90a462b56d578` | Fig. 3a (PCOT_walk_v2p23_cur_x016_s5) |
| `cot/cot_pcot_v2p33_cur_s3.toml` | fullbody_sapo_ep2499.pt | `3dc993c5dbc161bc07686316c006cdd74aa9f2a754bb53e9972f1a8a1030f3a6` | Fig. 3a (PCOT_walk_v2p33_cur_x016_s3) |
| `cot/cot_pcot_v2p33_cur_s4.toml` | fullbody_sapo_ep2499.pt | `f5e27347ee36ef97a7c57056650ef813f883c2c2703052a8a042cdee699efc4d` | Fig. 3a (PCOT_walk_v2p33_cur_x016_s4) |
| `cot/cot_pcot_v2p33_cur_s5.toml` | fullbody_sapo_ep2499.pt | `a12e493541c5e7e105e384aaa25a82c4ef206b7ea96bf79a2e9d098d6adc31da` | Fig. 3a (PCOT_walk_v2p33_cur_x016_s5) |
| `cot/cot_pcot_v2p43_cur_s3.toml` | fullbody_sapo_ep2650.pt | `d06b818411bdaaa5972b909edca2c0c78c88e58f516699258df3d1a704e75853` | Fig. 3a (PCOT_walk_v2p43_cur_x016_s3) |
| `cot/cot_pcot_v2p43_cur_s4.toml` | fullbody_sapo_ep2650.pt | `5d764adc3dbe2cb0fa5565a02ae8c23cc3298acb0a4bf2cfc55d2db2feb7b27a` | Fig. 3a (PCOT_walk_v2p43_cur_x016_s4) |
| `cot/cot_pcot_v2p43_cur_s5.toml` | fullbody_sapo_ep2650.pt | `8450f3897d0cbd4c8968c87fb34f084a367d5c01b9ce0798b690a1ac2a50bcc8` | Fig. 3a (PCOT_walk_v2p43_cur_x016_s5) |
| `cot/cot_pcot_v2p53_cur_s3.toml` | fullbody_sapo_ep2800.pt | `e021e91c291424f81f7f020627ac7e5367803474bb21c3995ab8d92cd0c238c8` | Fig. 3a (PCOT_walk_v2p53_cur_x016_s3) |
| `cot/cot_pcot_v2p53_cur_s4.toml` | fullbody_sapo_ep2800.pt | `fa51c4ef4e8b7f1d480d50c1afa36b5bdaa3554f2fdd09b8cf1607b8413fce20` | Fig. 3a (PCOT_walk_v2p53_cur_x016_s4) |
| `cot/cot_pcot_v2p53_cur_s5.toml` | fullbody_sapo_ep2800.pt | `dd811b17118f5814c2f9e57325253d228185f6f6ca482ccf94a68339b851399a` | Fig. 3a (PCOT_walk_v2p53_cur_x016_s5) |
| `cot/cot_pcot_v2p63_cur_s3.toml` | fullbody_sapo_ep2900.pt | `eb0a2d9ba56fd10f6e4ad89d2ac217a13d28fb648c83b88af098772a728b0b54` | Fig. 3a (PCOT_walk_v2p63_cur_x016_s3) |
| `cot/cot_pcot_v2p63_cur_s4.toml` | fullbody_sapo_ep2900.pt | `c1daf08d038aacaca9fd92ece2c9ed3a4f783e993b4c1ec10f7b1217040df94f` | Fig. 3a (PCOT_walk_v2p63_cur_x016_s4) |
| `cot/cot_pcot_v2p63_cur_s5.toml` | fullbody_sapo_ep2900.pt | `66c5c20e3852afe454c1f1ca8f5697554442ddf0794fdd672f63f6aca8acf34b` | Fig. 3a (PCOT_walk_v2p63_cur_x016_s5) |
| `cot/cot_pcot_v2p73_cur_s3.toml` | fullbody_sapo_ep3050.pt | `493546ad90dc973c3cf043b19417d9d3666353e4e6bae709ee04d5ee84c97bdd` | Fig. 3a (PCOT_walk_v2p73_cur_x016_s3) |
| `cot/cot_pcot_v2p73_cur_s4.toml` | fullbody_sapo_ep3050.pt | `0198bab578337282a9dba87c3bb83d7e214df7cbeb960202067a9d123929dcf4` | Fig. 3a (PCOT_walk_v2p73_cur_x016_s4) |
| `cot/cot_pcot_v2p73_cur_s5.toml` | fullbody_sapo_ep3050.pt | `f3d78b8300aee021b2bce5e72dae9f6c7d1e7ce7b6389eb511e03c724d1cda72` | Fig. 3a (PCOT_walk_v2p73_cur_x016_s5) |
| `cot_chain/cot_x16w_v1p63_warm_v1p53_s3.toml` | fullbody_sapo_ep0648.pt | `21d954e7edabcf3c9f083014b5467201ca7f0ef79aaf67d113d6b2616d550516` | Fig. 3a (X16W_walk_v1p63_warm_v1p53_s3) |
| `cot_chain/cot_x16w_v1p63_warm_v1p53_s4.toml` | fullbody_sapo_ep0648.pt | `e4b716d131b9e580fa209318ebbee70c67b64840e894df90197f47030e21329a` | Fig. 3a (X16W_walk_v1p63_warm_v1p53_s4) |
| `cot_chain/cot_x16w_v1p63_warm_v1p53_s5.toml` | fullbody_sapo_ep0648.pt | `13d978f0de295ade17f44ac991ebd48757209328b345dbf3eb4d08796a40531a` | Fig. 3a (X16W_walk_v1p63_warm_v1p53_s5) |
| `cot_chain/cot_x16w_v1p73_warm_v1p63_s3.toml` | fullbody_sapo_ep0648.pt | `3f6c2d6f3d99204149553771813e73e502930b31fdff9d85af5788e2094e9cf4` | Fig. 3a (X16W_walk_v1p73_warm_v1p63_s3) |
| `cot_chain/cot_x16w_v1p73_warm_v1p63_s4.toml` | fullbody_sapo_ep0648.pt | `1e7c404b0577990d7d89cfe1f9c653b69cfc1f069044871a2b2582dfe2838d9c` | Fig. 3a (X16W_walk_v1p73_warm_v1p63_s4) |
| `cot_chain/cot_x16w_v1p73_warm_v1p63_s5.toml` | fullbody_sapo_ep0648.pt | `bb00381d5cf62319fe67e44cbb808eed2d543964f29541f092d06ac2520db395` | Fig. 3a (X16W_walk_v1p73_warm_v1p63_s5) |
| `cot_chain/cot_x16w_v1p83_warm_v1p73_s3.toml` | fullbody_sapo_ep0648.pt | `86cae8fc68b0527a303bc5922033668ed0f1339f08a9b4509a70f34aec259016` | Fig. 3a (X16W_walk_v1p83_warm_v1p73_s3) |
| `cot_chain/cot_x16w_v1p83_warm_v1p73_s4.toml` | fullbody_sapo_ep0648.pt | `be1d8885377749ef86ed284c2f69a086127ff878440ef064064c4252c647f43f` | Fig. 3a (X16W_walk_v1p83_warm_v1p73_s4) |
| `cot_chain/cot_x16w_v1p83_warm_v1p73_s5.toml` | fullbody_sapo_ep0648.pt | `9f31f7e69aa010c47124d5f29c067c523f003de06046c0e6f6183267f5c76d73` | Fig. 3a (X16W_walk_v1p83_warm_v1p73_s5) |
| `cot_chain/cot_x16w_v1p93_warm_v1p83_s3.toml` | fullbody_sapo_ep0648.pt | `1302c9eab8029584c1a3ab335be491083d3198e59fbba3d49498d7995542ac17` | Fig. 3a (X16W_walk_v1p93_warm_v1p83_s3) |
| `cot_chain/cot_x16w_v1p93_warm_v1p83_s4.toml` | fullbody_sapo_ep0648.pt | `f9cd6459aabe4e26823346e40d15442b11ad6744863799a6e17bfb47e7d1c313` | Fig. 3a (X16W_walk_v1p93_warm_v1p83_s4) |
| `cot_chain/cot_x16w_v1p93_warm_v1p83_s5.toml` | fullbody_sapo_ep0648.pt | `7d745aba04b1b14dec0dee911724fca051f81326384ab4ed2a97e5f8471cc358` | Fig. 3a (X16W_walk_v1p93_warm_v1p83_s5) |
| `cot_chain/cot_x16w_v2p03_warm_v1p93_s3.toml` | fullbody_sapo_ep0648.pt | `f79315df81affb106129c3424a74c30bda0e77423e6db04c45c1486de947c8ff` | Fig. 3a (X16W_walk_v2p03_warm_v1p93_s3) |
| `cot_chain/cot_x16w_v2p03_warm_v1p93_s4.toml` | fullbody_sapo_ep0648.pt | `a4b7cd7e07fec735e98098d19684f2b2996c5ed53e0fa4e397d4b0dcd5943e59` | Fig. 3a (X16W_walk_v2p03_warm_v1p93_s4) |
| `cot_chain/cot_x16w_v2p03_warm_v1p93_s5.toml` | fullbody_sapo_ep0648.pt | `ce7fbce9ed7cb49da3ddddd38e5fc2dee870dd0472c3d3eb873cb640772d3f87` | Fig. 3a (X16W_walk_v2p03_warm_v1p93_s5) |
| `cot_chain/cot_x16w_v2p13_warm_v2p03_s4.toml` | fullbody_sapo_ep0648.pt | `5c54e4629b408401360fc57f1958f7dd35fe254ab8e1ef98752e7ff0caebae31` | Fig. 3a (X16W_walk_v2p13_warm_v2p03_s4) |
| `cot_chain/cot_x16w_v2p13_warm_v2p03_s5.toml` | fullbody_sapo_ep0648.pt | `4cdb24a8b6f95b5dc892d72bc8b9cc5085a665500d7cafc2b19f553afc14aabf` | Fig. 3a (X16W_walk_v2p13_warm_v2p03_s5) |
| `cot_chain/cot_x16w_v2p23_warm_v2p13_s4.toml` | fullbody_sapo_ep0648.pt | `032da989097a8d9f0b61653f02eb1cee32a5e5c244550f214813a91a3bdcf5db` | Fig. 3a (X16W_walk_v2p23_warm_v2p13_s4) |
| `cot_chain/cot_x16w_v2p23_warm_v2p13_s5.toml` | fullbody_sapo_ep0648.pt | `c37a202c7dc09ad48a90e2dadd2055c090ab7ccc273000112c83f197c1c18f3b` | Fig. 3a (X16W_walk_v2p23_warm_v2p13_s5) |
| `cot_chain/cot_x16w_v2p33_warm_v2p23_s5.toml` | fullbody_sapo_ep0648.pt | `7a263968c8bd6ae7b4625355efa0dedab949493355a3aa23c0a4f38be708a3f4` | Fig. 3a (X16W_walk_v2p33_warm_v2p23_s5) |
| `cot_chain/cot_x16w_v3p00_warm_v2p73_s5.toml` | fullbody_sapo_ep0900.pt | `f3f4caf2d6e02533d685689ac1b5e7deb246c314dcf1dfd83e7c7516fefbca79` | Fig. 3a (X16W_walk_v3p00_warm_v2p73_s5) |
| `cot_chain/cot_x16w_v3p25_warm_v3p00_s5.toml` | fullbody_sapo_ep0867.pt | `4316264a17ca43934412ea123a5c170c54f32baf15cd3bca1e9a5ed98f1d7d06` | Fig. 3a (X16W_walk_v3p25_warm_v3p00_s5) |
| `cot_chain/cot_x16w_v3p50_warm_v3p25_s5.toml` | fullbody_sapo_ep0867.pt | `f491d8c22d297b8592631b019715dac7bd8a146bfa2edc483f9c2acf23dbe1c4` | Fig. 3a (X16W_walk_v3p50_warm_v3p25_s5) |
| `cot_chain/cot_x16w_v3p75_warm_v3p50_s5.toml` | fullbody_sapo_ep0867.pt | `e8442c8fb255f376406ee1bcf41b8f425a6c973bef0060e0d947ca90014ecb6b` | Fig. 3a (X16W_walk_v3p75_warm_v3p50_s5) |
| `cot_chain/cot_x16w_v3p875_warm_v3p75_s5.toml` | fullbody_sapo_ep0689.pt | `2ea46885b51eebe83deaa47c9c1c1de90897a6e960ddd2d7e269425193de0607` | Fig. 3a (X16W_walk_v3p875_warm_v3p75_s5) |
| `cot_chain/cot_x16w_v4p00_warm_v3p75_s5.toml` | fullbody_sapo_ep0867.pt | `6796bb6cae0eeb2f8fd5d2daee97d3a291549d624403f25d008d52745a7bb2df` | Fig. 3a (X16W_walk_v4p00_warm_v3p75_s5) |
| `cot/cot_r16_pcot_v0p70_s3.toml` | fullbody_sapo_ep2000.pt | `64709ac084ecf864692694693478443b551fa898f3a67e27c1e87794e92ed864` | Fig. 3a (0.70 m/s; matched to the manifest's development run id by command and seed) |
| `cot/cot_pcot_v0p70_s4.toml` | fullbody_sapo_ep2000.pt | `684e8da2dbbace2b38349405bab05c0280c0c6eecda91edfc22814fce467d613` | Fig. 3a (0.70 m/s; matched to the manifest's development run id by command and seed) |
| `cot/cot_pcot_v0p70_s5.toml` | fullbody_sapo_ep2000.pt | `09f31f56c9edf9a10ced06ff0c2a007b73fbc1b6cd21452d8c376dbf7c091ce6` | Fig. 3a (0.70 m/s; matched to the manifest's development run id by command and seed) |
| `contact_study/walk_contact_c0_paper_s3.toml` | fullbody_sapo_ep2000.pt (the final checkpoint) | `c6a1df2bca867fca2a89cf455d4ab3f500bea6900f3b3541d0b0d4b82d8c9c92` | Table S18, Fig. S12 (Supplementary Note 13) |
| `contact_study/walk_contact_c0_paper_s5.toml` | fullbody_sapo_ep2000.pt (the final checkpoint) | `5b028072ca98f25e3b62e411bf3fa98e589b57225738ea1770f11884d1900ef2` | Table S18, Fig. S12 (Supplementary Note 13) |
| `contact_study/walk_contact_c0_paper_s6.toml` | fullbody_sapo_ep2000.pt (the final checkpoint) | `cdaea8d1ab1ccb6ee514b2a1c4b51ce17371edb8a5c864eb1358c42e4e6374fd` | Table S18, Fig. S12 (Supplementary Note 13) |
| `contact_study/walk_contact_c1_rhlsdef_s3.toml` | fullbody_sapo_ep2000.pt (the final checkpoint) | `13eb1eb37b2aa5e9afed32da604f74d33bfdce322ffc875f9c28fd2de394c94d` | Table S18, Fig. S12 (Supplementary Note 13) |
| `contact_study/walk_contact_c1_rhlsdef_s4.toml` | fullbody_sapo_ep2000.pt (the final checkpoint) | `35fb6abb9ecbfb5714a1bf1cfd0168ede5cdaa791f2a174712f0b069c695de81` | Table S18, Fig. S12 (Supplementary Note 13) |
| `contact_study/walk_contact_c1_rhlsdef_s5.toml` | fullbody_sapo_ep2000.pt (the final checkpoint) | `00e93ecfd25daf74c1cf95d760988992d4fabed61b1b1cfca18ed03330edc4e7` | Table S18, Fig. S12 (Supplementary Note 13) |
| `contact_study/walk_contact_c1_rhlsdef_s6.toml` | fullbody_sapo_ep2000.pt (the final checkpoint) | `eaa0100ce2d32d87aa8406db4b03677876928ab73766e5bc3d96f68e77aa9a04` | Table S18, Fig. S12 (Supplementary Note 13) |
| `contact_study/walk_contact_c2_mjdef_s3.toml` | fullbody_sapo_ep2000.pt (the final checkpoint) | `af3a3b641c9d88fc09b55f8f7038d9fd3048b8d816f5ce9e9452afa301b0b627` | Table S18, Fig. S12 (Supplementary Note 13) |
| `contact_study/walk_contact_c2_mjdef_s4.toml` | fullbody_sapo_ep2000.pt (the final checkpoint) | `0d40bd9c250ab129c2a25e51528e2b241dc19b18e05b65b8f1749d6de85dfa68` | Table S18, Fig. S12 (Supplementary Note 13) |
| `contact_study/walk_contact_c2_mjdef_s5.toml` | fullbody_sapo_ep2000.pt (the final checkpoint) | `45b6c9e247a9f2e42afea5e83b9e43b7729680b278d6af477c39f5134be72794` | Table S18, Fig. S12 (Supplementary Note 13) |
| `contact_study/walk_contact_c2_mjdef_s6.toml` | fullbody_sapo_ep2000.pt (the final checkpoint) | `9bf82a84d797182d02c5a4ae89b200bae22975786df0f9bcaffa622ba135f4dd` | Table S18, Fig. S12 (Supplementary Note 13) |
| `contact_study/walk_contact_c3_rhlsd05_s3.toml` | fullbody_sapo_ep2000.pt (the final checkpoint) | `faeec69027704c3fedff1e55f88553b91543dfa8fb0eb7d8276c8680eff505ff` | Table S18, Fig. S12 (Supplementary Note 13) |
| `contact_study/walk_contact_c3_rhlsd05_s4.toml` | fullbody_sapo_ep2000.pt (the final checkpoint) | `91d41d3a7f097331f7d27c2a7c5927a5b6b8d4493624b97820b15e24f41bfe2e` | Table S18, Fig. S12 (Supplementary Note 13) |
| `contact_study/walk_contact_c3_rhlsd05_s5.toml` | fullbody_sapo_ep2000.pt (the final checkpoint) | `4308a774a4b724a86c37a443e1faea81de6e6fc9b8770f667fa39d67aaff8424` | Table S18, Fig. S12 (Supplementary Note 13) |
| `contact_study/walk_contact_c3_rhlsd05_s6.toml` | fullbody_sapo_ep2000.pt (the final checkpoint) | `22ad5137f14b6d26b175bf9c1e5325aa5ba6ab7c7570f6d527866a64fe5d89ee` | Table S18, Fig. S12 (Supplementary Note 13) |
| `contact_study/sprint_contact_c1_rhlsdef_cap_v5p0_s3.toml` | fullbody_sapo_ep5000.pt (the final checkpoint) | `cad12a61597b00453cafcb8c15f91c66e0a080b5a9930bd81677dd4de8059139` | Supplementary Note 13 (the running retrain) |

The 25 single-clip policies of the muscle-body transfer check (Table S13) are listed by sha256 in `sim2sim/muscle/INPUTS.toml`.

Not listed: the six one-clip runs that did not pass (Table S8 reports their failure within the cap, read from their records).
The sha256 above for the COT sweep, A01, R5B, the ablation, R6, the Geyer generalists, the R18 control and the G1 runs are
from the paper's checkpoint manifest of 2026-11-25 (computed on the machines that hold the files; the ablation's from the
cluster's own list).
