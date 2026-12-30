package net.nerol.pvp_bot.bot.controller;

import net.nerol.pvp_bot.bot.controller.fsm.FSMBrain;

/** Which decision brain a BotPlayer runs. Selectable per-bot at runtime via {@code /pvpbot brain}. */
public enum BrainType {
    /** Tabular Q-table policy loaded from qtable.csv (the original behavior). */
    QTABLE,
    /** Neural-network policy loaded from policy.json (continuous obs, 360 yaw + pitch). */
    NEURAL,

    FSM,

    CHAMPION,
    TD_MAX,
    IMPROVE,
    /** The 4 final-test ("unseen") fighters from the study (robustness_eval.py), see Genome. */
    DEFENSIVE,
    STRAFER,
    BEGINNER,
    AGGRESSIVE,
    /** Kit DQN policy loaded from policy_kit_ppo_axe.json (66 obs + 5 held keys; sword kit: 8 actions,
     *  axe kit: 8 + 7 item actions). Exported by demo_kit_env.py. */
    KIT_NEURAL,
    /** Paper-study bots exported from the frozen runs: study_qtable.csv, study_dqn.json (ReLU),
     *  study_ppo.json (Tanh). Trained in the paper simulator (13 inputs, 15 actions). */
    STUDY_QTABLE,
    STUDY_DQN,
    STUDY_PPO
}