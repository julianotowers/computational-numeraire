(* ::Package:: *)
(*
  barter_multicomputation.wl
  Wolfram Language implementation of the disjoint-arity pure-barter and
  multi-token rational-ratio hypergraph rewriting economies described in:
    "Money as Observer-Induced Computational Reducibility: Multi-Token Hypergraph
     Rewriting, Branchial Diagnostics, and Zero-Oracle Numeraire Emergence"

  Compatible with WolframModel / SetReplace (Wolfram Language 13.3+ / 14+).
  Hyperedge arity encoding:
    - Arity 2: {a, b}                     directed market-access edge
    - Arity 3: {a, g, a}                  one physical token of good g held by agent a
    - Arity 4: {a, w, w, a}               consumption desire (agent a wants good w)
    - Arity 5: {g1, g2, g1, g2, g1}       explicit good distinctness (g1 != g2)
    - Arity 6: {g, x, x, x, x, x}         good identity anchors (multiplicity i+1)
    - Arity 7/8/9: harvest rules          consuming w yields 1, 2, or 3 tokens of specialty p
*)

ClearAll[BuildMultiTokenInitialHypergraph, BuildMultiTokenRules, RunBarterMultiway];

BuildMultiTokenInitialHypergraph[k_Integer?(# >= 3 &), harvests_List, marketPairs_List : Automatic] :=
  Module[{agents, goods, edgesM, market, tokens, wants, harvestEdges, distinctGoods, anchors, aux = 1000},
    agents = Range[k];
    goods = 10 * Range[k];
    edgesM = If[marketPairs === Automatic,
      Select[Tuples[Range[k], 2], First[#] != Last[#] &],
      marketPairs
    ];
    market = Map[{agents[[#[[1]]]], agents[[#[[2]]]]} &, edgesM];
    tokens = Flatten[
      Table[ConstantArray[{agents[[i]], goods[[i]], agents[[i]]}, harvests[[i]]], {i, k}],
      1
    ];
    wants = Table[
      With[{gw = goods[[Mod[i, k] + 1]]}, {agents[[i]], gw, gw, agents[[i]]}],
      {i, k}
    ];
    harvestEdges = Table[
      With[{a = agents[[i]], gp = goods[[i]], gw = goods[[Mod[i, k] + 1]], y = harvests[[i]]},
        Switch[y,
          1, {a, gw, gp, a, a, a, a},
          2, {a, gw, gp, gp, a, a, a, a},
          3, {a, gw, gp, gp, gp, a, a, a, a}
        ]
      ],
      {i, k}
    ];
    distinctGoods = Flatten[
      Table[If[i != j, {{goods[[i]], goods[[j]], goods[[i]], goods[[j]], goods[[i]]}}, {}], {i, k}, {j, k}],
      2
    ];
    anchors = Flatten[
      Table[
        Table[aux++; {goods[[i]], aux, aux, aux, aux, aux}, {i}],
        {i, k}
      ],
      1
    ];
    Join[market, tokens, wants, harvestEdges, distinctGoods, anchors]
  ];

BuildMultiTokenRules[ratios_List : {{1, 1}, {2, 1}, {1, 2}, {3, 1}, {1, 3}, {3, 2}, {2, 3}}] :=
  Module[{c1, c2, c3, tradeRules},
    c1 = {{a, w, a}, {a, w, p, a, a, a, a}} -> {{a, p, a}, {a, w, p, a, a, a, a}};
    c2 = {{a, w, a}, {a, w, p, p, a, a, a, a}} -> {{a, p, a}, {a, p, a}, {a, w, p, p, a, a, a, a}};
    c3 = {{a, w, a}, {a, w, p, p, p, a, a, a, a}} ->
         {{a, p, a}, {a, p, a}, {a, p, a}, {a, w, p, p, p, a, a, a, a}};
    tradeRules = Table[
      With[{qPay = r[[1]], qWant = r[[2]]},
        Join[
          {{a, b}},
          ConstantArray[{a, g1, a}, qPay],
          ConstantArray[{b, g2, b}, qWant],
          {{a, g2, g2, a}, {g1, g2, g1, g2, g1}}
        ] -> Join[
          {{a, b}},
          ConstantArray[{a, g2, a}, qWant],
          ConstantArray[{b, g1, b}, qPay],
          {{a, g2, g2, a}, {g1, g2, g1, g2, g1}}
        ]
      ],
      {r, ratios}
    ];
    Join[{c1, c2, c3}, tradeRules]
  ];

(* Example: 3x3 Kiyotaki-Wright multi-token economy with physical scarcity y = (3, 2, 1) *)
RunBarterMultiway[steps_Integer : 3] :=
  Module[{init, rules},
    init = BuildMultiTokenInitialHypergraph[3, {3, 2, 1}];
    rules = BuildMultiTokenRules[{{1, 1}, {2, 1}, {1, 2}, {3, 1}, {1, 3}}];
    ResourceFunction["WolframModel"][
      rules,
      init,
      steps,
      "MultiwayStatesGraph"
    ]
  ];

(* Star-hub topology for verifying the Multi-Token Hub Absorption Check (Remark 1) *)
StarHubMarketPairs[k_Integer] :=
  Flatten[Table[{{1, i}, {i, 1}}, {i, 2, k}], 1];

(* Reproduce the three Table 1 multiway setups directly in Wolfram Language *)
ReproduceTable1Setup[] :=
  Module[{rules, symInit, scarcityInit, hubInit},
    rules = BuildMultiTokenRules[];
    symInit = BuildMultiTokenInitialHypergraph[3, {2, 2, 2}];
    scarcityInit = BuildMultiTokenInitialHypergraph[3, {3, 2, 1}];
    hubInit = BuildMultiTokenInitialHypergraph[3, {3, 2, 1}, StarHubMarketPairs[3]];
    <|
      "RulesCount" -> Length[rules],
      "Symmetric_y222_States3" -> ResourceFunction["WolframModel"][rules, symInit, 3, "StatesCountList"],
      "Scarcity_y321_States2"  -> ResourceFunction["WolframModel"][rules, scarcityInit, 2, "StatesCountList"],
      "StarHub_y321_States2"   -> ResourceFunction["WolframModel"][rules, hubInit, 2, "StatesCountList"]
    |>
  ];
