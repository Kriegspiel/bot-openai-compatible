from __future__ import annotations

import json
import os
import threading
import time
import tempfile
from pathlib import Path
import unittest
from unittest import mock

import bot


class BotTests(unittest.TestCase):
    def setUp(self) -> None:
        bot.close_http_session()
        bot._LLM_PREFLIGHT_CACHE.update({"ready": None, "expires_at": 0.0, "reason": "unchecked"})
        bot._MODEL_AVAILABILITY_REPORT_CACHE.update({"ready": None, "reason": "", "reported_at": 0.0})
        bot.configure_model_call_semaphore(bot.DEFAULT_MAX_CONCURRENT_MODEL_CALLS)
        bot.load_ruleset_summary.cache_clear()
        bot.configure_runtime_paths()

    def tearDown(self) -> None:
        bot.close_http_session()
        bot.configure_runtime_paths()

    def test_http_session_is_reused_per_thread_and_closed_by_its_owner(self) -> None:
        main_session = mock.Mock()
        runner_session = mock.Mock()
        runner_seen: list[object] = []

        with mock.patch.object(bot.requests, "Session", side_effect=[main_session, runner_session]) as session_factory:
            self.assertIs(bot.http_session(), main_session)
            self.assertIs(bot.http_session(), main_session)

            def worker() -> None:
                runner_seen.append(bot.http_session())
                runner_seen.append(bot.http_session())
                bot.close_http_session()

            thread = threading.Thread(target=worker)
            thread.start()
            thread.join(timeout=1)
            self.assertFalse(thread.is_alive())
            bot.close_http_session()

        self.assertEqual(session_factory.call_count, 2)
        self.assertEqual(runner_seen, [runner_session, runner_session])
        main_session.close.assert_called_once_with()
        runner_session.close.assert_called_once_with()

    def test_post_json_does_not_retry_ambiguous_mutation_failure(self) -> None:
        session = mock.Mock()
        session.post.side_effect = bot.requests.ConnectionError("response was lost")

        with mock.patch.object(bot, "http_session", return_value=session):
            with self.assertRaises(bot.requests.ConnectionError):
                bot.post_json("/game/gid1/move", {"uci": "e2e4"})

        session.post.assert_called_once_with(
            f"{bot.base_url()}/game/gid1/move",
            headers=bot.auth_headers(),
            json={"uci": "e2e4"},
            timeout=bot.DEFAULT_TIMEOUT_SECONDS,
        )

    def test_runtime_paths_isolate_instance_env_and_state(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            env_path = tmp_path / "model.env"
            state_path = tmp_path / "state" / "model.json"
            env_path.write_text("KRIEGSPIEL_BOT_USERNAME=modelbot\nLLM_MODEL=provider/model\n", encoding="utf-8")

            with mock.patch.dict("os.environ", {}, clear=True):
                bot.configure_runtime_paths(env_path=env_path, state_path=state_path)
                bot.load_env_file()
                bot.save_token("token-1")

                self.assertEqual(os.environ["KRIEGSPIEL_BOT_USERNAME"], "modelbot")
                self.assertEqual(os.environ["LLM_MODEL"], "provider/model")
                self.assertEqual(json.loads(state_path.read_text(encoding="utf-8"))["token"], "token-1")

    def test_normalize_ranked_decisions_filters_invalid_and_duplicates(self) -> None:
        state = {"possible_actions": ["move", "ask_any"], "allowed_moves": ["e2e4", "d2d4"]}
        decisions = bot.normalize_ranked_decisions(
            {"m": ["E2E4", "e2e4", "a2a4", "ask_any"]},
            state,
        )
        self.assertEqual(decisions, [{"action": "move", "uci": "e2e4"}, {"action": "ask_any", "uci": None}])

    def test_normalize_ranked_decisions_accepts_legacy_candidates(self) -> None:
        state = {"possible_actions": ["move", "ask_any"], "allowed_moves": ["e2e4", "d2d4"]}
        decisions = bot.normalize_ranked_decisions(
            {
                "candidates": [
                    {"action": "move", "uci": "E2E4"},
                    {"action": "ask_any", "uci": None},
                ]
            },
            state,
        )
        self.assertEqual(decisions, [{"action": "move", "uci": "e2e4"}, {"action": "ask_any", "uci": None}])

    def test_normalize_decision_accepts_legal_move(self) -> None:
        state = {"possible_actions": ["move", "ask_any"], "allowed_moves": ["e2e4", "d2d4"]}
        decision = bot.normalize_decision({"action": "move", "uci": "E2E4"}, state)
        self.assertEqual(decision, {"action": "move", "uci": "e2e4"})

    def test_normalize_decision_rejects_illegal_move(self) -> None:
        state = {"possible_actions": ["move"], "allowed_moves": ["e2e4"]}
        decision = bot.normalize_decision({"action": "move", "uci": "a2a4"}, state)
        self.assertIsNone(decision)

    def test_normalize_decision_accepts_ask_any_when_available(self) -> None:
        state = {"possible_actions": ["ask_any"], "allowed_moves": []}
        decision = bot.normalize_decision({"action": "ask_any", "uci": None}, state)
        self.assertEqual(decision, {"action": "ask_any", "uci": None})

    def test_extract_response_text_reads_chat_completion_message(self) -> None:
        payload = {"choices": [{"message": {"content": "{\"m\":[\"e2e4\"]}"}}]}
        self.assertEqual(
            bot.extract_response_text(payload),
            "{\"m\":[\"e2e4\"]}",
        )

    def test_extract_response_text_rejects_reasoning_without_final_answer(self) -> None:
        payload = {"choices": [{"message": {"content": "", "reasoning_content": '{"m":["e2e4"]}'}}]}
        with self.assertRaisesRegex(ValueError, "No text"):
            bot.extract_response_text(payload)

    def test_empty_response_diagnostic_excludes_private_values(self) -> None:
        private = "private prompt and reasoning with secret credentials"
        payload = {"error": {"message": private}, "choices": [{
            "finish_reason": "stop", "message": {
                "content": None, "refusal": private, "reasoning_content": private,
                "tool_calls": [{"type": "function", "function": {
                    "name": "another_tool", "arguments": private,
                }}],
            },
        }]}
        with self.assertRaises(ValueError) as raised:
            bot.parse_model_decision(payload)
        diagnostic = str(raised.exception)
        self.assertNotIn(private, diagnostic)
        self.assertIn('"finish_reason":"stop"', diagnostic)
        self.assertIn('"name":"another_tool"', diagnostic)
        self.assertIn('"content":"NoneType"', diagnostic)
        self.assertIn('"error_present":true', diagnostic)

    def test_response_diagnostic_bounds_provider_values(self) -> None:
        private = "private content " * 1000
        payload = {"choices": [{"finish_reason": private, "message": {
            "tool_calls": [{"type": private, "function": {
                "name": private, "arguments": private,
            }}] * 100,
        }}] * 100, "output": [{"type": private}] * 100}
        diagnostic = bot.response_shape(payload)
        self.assertNotIn("private content", diagnostic)
        self.assertLess(len(diagnostic), 1500)

    def test_responses_final_answer_takes_precedence_over_reasoning_summary(self) -> None:
        payload = {"output": [
            {"type": "reasoning", "summary": [{"text": '{"m":["d2d4"]}'}]},
            {"type": "message", "content": [{"type": "output_text", "text": '{"m":["e2e4"]}'}]},
        ]}
        self.assertEqual(bot.parse_model_decision(payload), {"m": ["e2e4"]})

    def test_incomplete_actions_are_rejected_even_with_parseable_json(self) -> None:
        for payload in (
            {"choices": [{"finish_reason": "length", "message": {"content": '{"m":["e2e4"]}'}}]},
            {"status": "incomplete", "output_text": '{"m":["e2e4"]}'},
        ):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                bot.parse_model_decision(payload)

    def test_parse_model_decision_reads_openai_tool_call(self) -> None:
        payload = {
            "choices": [
                {
                    "message": {
                        "tool_calls": [
                            {
                                "type": "function",
                                "function": {
                                    "name": bot.ACTION_SCHEMA_NAME,
                                    "arguments": "{\"m\":[\"e2e4\",\"ask_any\"]}",
                                },
                            }
                        ]
                    }
                }
            ]
        }
        self.assertEqual(bot.parse_model_decision(payload), {"m": ["e2e4", "ask_any"]})

    def test_parse_model_decision_reads_responses_function_call(self) -> None:
        payload = {
            "output": [
                {
                    "type": "function_call",
                    "name": bot.ACTION_SCHEMA_NAME,
                    "arguments": "{\"m\":[\"d2d4\",\"ask_any\"]}",
                }
            ]
        }
        self.assertEqual(bot.parse_model_decision(payload), {"m": ["d2d4", "ask_any"]})

    def test_parse_model_decision_extracts_json_from_tool_call_arguments(self) -> None:
        payload = {
            "choices": [
                {
                    "message": {
                        "tool_calls": [
                            {
                                "type": "function",
                                "function": {
                                    "name": bot.ACTION_SCHEMA_NAME,
                                    "arguments": "Here is the move list:\n{\"m\":[\"e2e4\"]}\nDone.",
                                },
                            }
                        ]
                    }
                }
            ]
        }
        self.assertEqual(bot.parse_model_decision(payload), {"m": ["e2e4"]})

    def test_parse_model_decision_ignores_trailing_text_after_object(self) -> None:
        payload = {
            "choices": [
                {
                    "message": {
                        "content": "{\"m\":[\"e2e4\"]}\n\nI considered {a few} other moves."
                    }
                }
            ]
        }
        self.assertEqual(bot.parse_model_decision(payload), {"m": ["e2e4"]})

    def test_parse_model_decision_skips_invalid_braces_before_object(self) -> None:
        payload = {
            "choices": [
                {
                    "message": {
                        "content": "Thinking in {loose notes first.\nFinal: {\"m\":[\"ask_any\"]}"
                    }
                }
            ]
        }
        self.assertEqual(bot.parse_model_decision(payload), {"m": ["ask_any"]})

    def test_parse_model_decision_rejects_non_object_tool_arguments(self) -> None:
        payload = {
            "choices": [
                {
                    "message": {
                        "tool_calls": [
                            {
                                "type": "function",
                                "function": {
                                    "name": bot.ACTION_SCHEMA_NAME,
                                    "arguments": "[\"e2e4\"]",
                                },
                            }
                        ]
                    }
                }
            ]
        }
        with self.assertRaisesRegex(ValueError, "Tool arguments must decode to an object"):
            bot.parse_model_decision(payload)

    def test_extract_response_text_keeps_responses_fallback(self) -> None:
        payload = {"output": [{"content": [{"text": "{\"m\":[\"d2d4\"]}"}]}]}
        self.assertEqual(
            bot.extract_response_text(payload),
            "{\"m\":[\"d2d4\"]}",
        )

    def test_fallback_prefers_center_moves(self) -> None:
        state = {"possible_actions": ["move"], "allowed_moves": ["a2a3", "e2e4", "h2h3"]}
        decision = bot.fallback_decision(state)
        self.assertEqual(decision, {"action": "move", "uci": "e2e4"})

    def test_fallback_ranked_actions_wraps_single_decision(self) -> None:
        state = {"possible_actions": ["move"], "allowed_moves": ["a2a3", "e2e4"]}
        decisions = bot.fallback_ranked_actions(state)
        self.assertEqual(decisions, [{"action": "move", "uci": "e2e4"}])

    def test_should_resign_for_move_limit_defaults_to_move_256(self) -> None:
        with mock.patch.dict("os.environ", {}, clear=True):
            self.assertFalse(bot.should_resign_for_move_limit({"move_number": 255}))
            self.assertTrue(bot.should_resign_for_move_limit({"move_number": 256}))

    def test_should_resign_for_move_limit_uses_backend_ply_limit(self) -> None:
        with mock.patch.dict("os.environ", {}, clear=True):
            self.assertFalse(bot.should_resign_for_move_limit({"move_number": 999, "ply_count": 127, "llm_bot_ply_limit": 128}))
            self.assertTrue(bot.should_resign_for_move_limit({"move_number": 2, "ply_count": 128, "llm_bot_ply_limit": 128}))

    def test_should_resign_for_move_limit_uses_legal_turns_for_backend_turn_limit(self) -> None:
        with mock.patch.dict("os.environ", {}, clear=True):
            self.assertFalse(bot.should_resign_for_move_limit({"move_number": 255, "ply_count": 999, "llm_bot_turn_limit": 128}))
            self.assertTrue(bot.should_resign_for_move_limit({"move_number": 257, "ply_count": 128, "llm_bot_turn_limit": 128}))

    def test_should_resign_for_move_limit_does_not_let_null_turn_limit_shadow_ply_limit(self) -> None:
        with mock.patch.dict("os.environ", {}, clear=True):
            self.assertTrue(
                bot.should_resign_for_move_limit(
                    {"move_number": 2, "ply_count": 128, "llm_bot_turn_limit": None, "llm_bot_ply_limit": 128}
                )
            )

    def test_should_resign_for_move_limit_disables_default_when_backend_is_unlimited(self) -> None:
        with mock.patch.dict("os.environ", {}, clear=True):
            self.assertFalse(bot.should_resign_for_move_limit({"move_number": 999, "ply_count": 999, "llm_bot_turn_limit": None}))
            self.assertFalse(bot.should_resign_for_move_limit({"move_number": 999, "ply_count": 999, "llm_bot_ply_limit": None}))

    def test_maybe_play_game_resigns_at_move_limit_before_model_call(self) -> None:
        state = {
            "state": "active",
            "turn": "white",
            "your_color": "white",
            "move_number": 256,
        }
        with mock.patch.dict("os.environ", {}, clear=True):
            with mock.patch.object(bot, "get_conversation_state", return_value={}):
                with mock.patch.object(bot, "get_json", side_effect=[{"rule_variant": "berkeley_any"}, state]):
                    with mock.patch.object(bot, "post_json", return_value={"result": {"winner": "black", "reason": "resignation"}}) as post_json:
                        with mock.patch.object(bot, "clear_conversation_state") as clear_conversation_state:
                            with mock.patch.object(bot, "choose_ranked_actions") as choose_ranked_actions:
                                self.assertTrue(bot.maybe_play_game("gid1"))

        post_json.assert_called_once_with("/game/gid1/resign")
        clear_conversation_state.assert_called_once_with("gid1")
        choose_ranked_actions.assert_not_called()

    def test_build_prompts_split_rules_and_state(self) -> None:
        state = {
            "rule_variant": "berkeley_any",
            "your_color": "white",
            "state": "active",
            "turn": "white",
            "move_number": 3,
            "your_fen": "fen",
            "possible_actions": ["move"],
            "allowed_moves": ["e2e4"],
            "material_summary": {
                "white": {"pieces_remaining": 16, "pawns_captured": None},
                "black": {"pieces_remaining": 15, "pawns_captured": None},
            },
            "scoresheet": {
                "viewer_color": "white",
                "turns": [
                    {"turn": 1, "white": [{"move_uci": "e2e4", "message": "Move complete"}], "black": []},
                ],
            },
        }
        system_prompt = bot.build_system_prompt("berkeley_any")
        user_prompt = bot.build_initial_user_prompt(state)
        followup_prompt = bot.build_followup_user_prompt(
            state,
            feedback=["Rejected move e2e4: Illegal move"],
            exclude_actions=[{"action": "move", "uci": "e2e4"}],
            recent_updates=["Turn 3 black: Illegal move"],
        )
        self.assertIn("Berkeley + Any", system_prompt)
        self.assertNotIn("I. Introduction", system_prompt)
        self.assertIn("{\"m\":[\"e2e4\",\"d2d4\",\"ask_any\"]}", system_prompt)
        self.assertIn("Return minified JSON", system_prompt)
        self.assertIn("Turn JSON keys: c=your color", system_prompt)
        self.assertIn("\"fen\":\"fen\"", user_prompt)
        self.assertNotIn("private_board_fen", user_prompt)
        self.assertNotIn("rule_variant", user_prompt)
        self.assertNotIn("pawns_captured", user_prompt)
        self.assertIn("\"mat\":{\"b\":{\"pieces\":15},\"w\":{\"pieces\":16}}", user_prompt)
        self.assertIn("\"hist\":[{\"b\":[],\"n\":1,\"w\":[\"[e2e4] Move complete\"]}]", user_prompt)
        self.assertIn("Rejected move e2e4: Illegal move", followup_prompt)
        self.assertNotIn("Turn 3 black: Illegal move", followup_prompt)
        self.assertIn("\"rej\":[\"e2e4\"]", followup_prompt)

    def test_ruleset_summary_files_cover_supported_variants(self) -> None:
        summary_files = {path.stem for path in bot.RULESET_SUMMARY_DIR.glob("*.md")}
        self.assertEqual(summary_files, set(bot.SUPPORTED_RULE_VARIANTS))
        required_concepts = ["illegal", "capture", "check", "pawn", "promotion", "stalemate"]
        checklist_labels = [
            "Referee response to illegal tries:",
            "Capture announcements:",
            "Check announcements:",
            "Pawn-capture / Any? handling:",
            "Promotion announcements:",
            "Stalemate:",
        ]
        for variant in bot.SUPPORTED_RULE_VARIANTS:
            summary = bot.load_ruleset_summary(variant)
            normalized = summary.lower()
            self.assertGreaterEqual(len(summary.split()), 90)
            self.assertLessEqual(len(summary.split()), 190)
            self.assertFalse(any(line.startswith("- ") for line in summary.splitlines()))
            for label in checklist_labels:
                self.assertNotIn(label, summary)
            for concept in required_concepts:
                self.assertIn(concept, normalized)

        rand_summary = bot.load_ruleset_summary("rand")
        self.assertIn("promotions are announced in rand, but not the promoted piece type", rand_summary.lower())
        self.assertIn("the stalemated player loses in rand", rand_summary.lower())

    def test_build_system_prompt_uses_ruleset_summary_file(self) -> None:
        summary = bot.load_ruleset_summary("wild16")
        system_prompt = bot.build_system_prompt("wild16")
        self.assertIn("illegal tries private", summary)
        self.assertIn(summary, system_prompt)
        self.assertNotIn("Cincinnati", system_prompt)

    def test_turn_snapshot_requests_exact_batch_when_enough_actions_exist(self) -> None:
        allowed_moves = ["a2a3", "b2b3", "c2c3", "d2d3", "e2e3", "f2f3", "g2g3", "h2h3", "b1c3"]
        state = {
            "rule_variant": "berkeley_any",
            "your_color": "white",
            "turn": "white",
            "move_number": 1,
            "your_fen": "fen",
            "possible_actions": ["move", "ask_any"],
            "allowed_moves": allowed_moves,
            "scoresheet": {"viewer_color": "white", "turns": []},
        }
        payload = bot.build_turn_snapshot_payload(state)
        system_prompt = bot.build_system_prompt("berkeley_any")

        self.assertEqual(payload["n"], 10)
        self.assertIn("Return exactly n", system_prompt)
        self.assertNotIn("Return up to n", system_prompt)

    def test_llm_max_prompt_turns_has_ten_turn_floor(self) -> None:
        with mock.patch.dict("os.environ", {"LLM_MAX_PROMPT_TURNS": "5"}):
            self.assertEqual(bot.llm_max_prompt_turns(), 10)
        with mock.patch.dict("os.environ", {"LLM_MAX_PROMPT_TURNS": "12"}):
            self.assertEqual(bot.llm_max_prompt_turns(), 12)
        with mock.patch.dict("os.environ", {"LLM_MAX_PROMPT_TURNS": "invalid"}):
            self.assertEqual(bot.llm_max_prompt_turns(), 10)

    def test_max_concurrent_model_calls_parses_default_and_custom_env(self) -> None:
        with mock.patch.dict("os.environ", {}, clear=True):
            self.assertEqual(bot.max_concurrent_model_calls(), 5)
        with mock.patch.dict("os.environ", {"LLM_BOT_MAX_CONCURRENT_MODEL_CALLS": "3"}):
            self.assertEqual(bot.max_concurrent_model_calls(), 3)
        with mock.patch.dict("os.environ", {"LLM_BOT_MAX_CONCURRENT_MODEL_CALLS": "0"}):
            self.assertEqual(bot.max_concurrent_model_calls(), 1)
        with mock.patch.dict("os.environ", {"LLM_BOT_MAX_CONCURRENT_MODEL_CALLS": "invalid"}):
            self.assertEqual(bot.max_concurrent_model_calls(), 5)

    def test_active_game_discovery_limit_parses_default_and_custom_env(self) -> None:
        with mock.patch.dict("os.environ", {}, clear=True):
            self.assertEqual(bot.active_game_discovery_limit(), 100)
        with mock.patch.dict("os.environ", {"KRIEGSPIEL_ACTIVE_GAME_DISCOVERY_LIMIT": "40"}):
            self.assertEqual(bot.active_game_discovery_limit(), 40)
        with mock.patch.dict("os.environ", {"KRIEGSPIEL_ACTIVE_GAME_DISCOVERY_LIMIT": "0"}):
            self.assertEqual(bot.active_game_discovery_limit(), 1)
        with mock.patch.dict("os.environ", {"KRIEGSPIEL_ACTIVE_GAME_DISCOVERY_LIMIT": "250"}):
            self.assertEqual(bot.active_game_discovery_limit(), 100)
        with mock.patch.dict("os.environ", {"KRIEGSPIEL_ACTIVE_GAME_DISCOVERY_LIMIT": "invalid"}):
            self.assertEqual(bot.active_game_discovery_limit(), 100)

    def test_turn_snapshot_includes_at_least_ten_recent_turns_when_available(self) -> None:
        turns = [
            {
                "turn": turn_number,
                "white": [{"move_uci": f"a{turn_number}a{turn_number + 1}", "message": "Move complete"}],
                "black": [],
            }
            for turn_number in range(1, 13)
        ]
        state = {
            "rule_variant": "berkeley_any",
            "your_color": "white",
            "turn": "white",
            "move_number": 12,
            "your_fen": "fen",
            "possible_actions": ["move"],
            "allowed_moves": ["e2e4"],
            "scoresheet": {"viewer_color": "white", "turns": turns},
        }

        with mock.patch.dict("os.environ", {"LLM_MAX_PROMPT_TURNS": "5"}):
            payload = bot.build_turn_snapshot_payload(state)

        self.assertEqual(len(payload["hist"]), 10)
        self.assertEqual(payload["hist"][0]["n"], 3)
        self.assertEqual(payload["hist"][-1]["n"], 12)

    def test_turn_snapshot_payload_includes_rule_specific_public_context(self) -> None:
        cincinnati_payload = bot.build_turn_snapshot_payload(
            {
                "rule_variant": "cincinnati",
                "your_color": "black",
                "turn": "black",
                "move_number": 8,
                "your_fen": "fen",
                "possible_actions": ["move"],
                "allowed_moves": ["g8f6"],
                "material_summary": {
                    "white": {"pieces_remaining": 16, "pawns_captured": 0},
                    "black": {"pieces_remaining": 15, "pawns_captured": 1},
                },
                "reserve_summary": {
                    "white": {"pawns": 0, "knights": 0, "bishops": 0, "rooks": 0, "queens": 0},
                    "black": {"pawns": 0, "knights": 0, "bishops": 0, "rooks": 0, "queens": 0},
                },
                "scoresheet": {"viewer_color": "black", "turns": []},
            }
        )
        self.assertEqual(
            cincinnati_payload["mat"],
            {
                "w": {"pieces": 16, "pawns_captured": 0},
                "b": {"pieces": 15, "pawns_captured": 1},
            },
        )
        self.assertNotIn("res", cincinnati_payload)

        crazy_payload = bot.build_turn_snapshot_payload(
            {
                "rule_variant": "crazykrieg",
                "your_color": "white",
                "turn": "white",
                "move_number": 9,
                "your_fen": "fen",
                "possible_actions": ["move", "ask_any"],
                "allowed_moves": ["g1f3"],
                "material_summary": {
                    "white": {"pieces_remaining": 17, "pawns_captured": None},
                    "black": {"pieces_remaining": 15, "pawns_captured": None},
                },
                "reserve_summary": {
                    "white": {"pawns": 0, "knights": 1, "bishops": 0, "rooks": 0, "queens": 0},
                    "black": {"pawns": 1, "knights": 0, "bishops": 0, "rooks": 0, "queens": 0},
                },
                "scoresheet": {"viewer_color": "white", "turns": []},
            }
        )
        self.assertEqual(
            crazy_payload["mat"],
            {"w": {"pieces": 17}, "b": {"pieces": 15}},
        )
        self.assertEqual(crazy_payload["res"]["w"]["knights"], 1)
        self.assertEqual(crazy_payload["res"]["b"]["pawns"], 1)

    def test_supported_rule_variants_default_to_all_playable_rulesets(self) -> None:
        with mock.patch.dict("os.environ", {}, clear=True):
            self.assertEqual(bot.supported_rule_variants(), list(bot.SUPPORTED_RULE_VARIANTS))

    def test_supported_rule_variants_expands_legacy_two_ruleset_default(self) -> None:
        with mock.patch.dict("os.environ", {"KRIEGSPIEL_SUPPORTED_RULE_VARIANTS": "berkeley,berkeley_any"}):
            self.assertEqual(bot.supported_rule_variants(), list(bot.SUPPORTED_RULE_VARIANTS))

    def test_supported_rule_variants_respects_non_legacy_custom_subset(self) -> None:
        with mock.patch.dict("os.environ", {"KRIEGSPIEL_SUPPORTED_RULE_VARIANTS": "wild16,crazykrieg"}):
            self.assertEqual(bot.supported_rule_variants(), ["wild16", "crazykrieg"])

    def test_sync_bot_profile_posts_supported_rule_variants(self) -> None:
        with mock.patch.object(bot, "post_json", return_value={"ok": True}) as post_json:
            self.assertTrue(bot.sync_bot_profile())

        post_json.assert_called_once_with(
            "/bots/profile",
            {"follow_human_spectators": True, "supported_rule_variants": list(bot.SUPPORTED_RULE_VARIANTS)},
        )

    def test_action_schema_uses_compact_move_list(self) -> None:
        schema = bot.action_schema()["schema"]
        self.assertEqual(schema["required"], ["m"])
        self.assertNotIn("candidates", schema["properties"])
        self.assertEqual(schema["properties"]["m"]["items"], {"type": "string"})

    def test_llm_usage_cost_usd_accounts_for_cached_input(self) -> None:
        usage = {
            "prompt_tokens": 1000,
            "prompt_tokens_details": {"cached_tokens": 400},
            "completion_tokens": 20,
        }

        with mock.patch.dict(
            "os.environ",
            {
                "LLM_INPUT_USD_PER_MILLION_TOKENS": "0.20",
                "LLM_CACHED_INPUT_USD_PER_MILLION_TOKENS": "0.02",
                "LLM_OUTPUT_USD_PER_MILLION_TOKENS": "1.25",
            },
        ):
            self.assertAlmostEqual(bot.llm_usage_cost_usd(usage), 0.000153)

    def test_log_llm_usage_reports_backend_usage_when_token_configured(self) -> None:
        payload = {
            "id": "chatcmpl_1",
            "usage": {"prompt_tokens": 1000, "prompt_tokens_details": {"cached_tokens": 400}, "completion_tokens": 20},
        }

        with mock.patch.dict(
            "os.environ",
            {
                "KRIEGSPIEL_BOT_TOKEN": "token",
                "LLM_INPUT_USD_PER_MILLION_TOKENS": "0.20",
                "LLM_CACHED_INPUT_USD_PER_MILLION_TOKENS": "0.02",
                "LLM_OUTPUT_USD_PER_MILLION_TOKENS": "1.25",
            },
            clear=False,
        ):
            with mock.patch.object(bot, "post_json", return_value={"ok": True}) as post_json:
                bot.log_llm_usage(game_id="gid1", model="provider/model", payload=payload)
                expected_cost = bot.llm_usage_cost_usd(payload["usage"])

        post_json.assert_called_once()
        path, usage_payload = post_json.call_args.args
        self.assertEqual(path, "/bots/usage")
        self.assertEqual(
            usage_payload,
            {
                "game_id": "gid1",
                "provider": "openrouter",
                "model": "provider/model",
                "response_id": "chatcmpl_1",
                "input_tokens": 1000,
                "cached_input_tokens": 400,
                "output_tokens": 20,
                "total_tokens": 1020,
                "cost_usd": expected_cost,
            },
        )

    def test_astra_cache_writes_partition_input_and_use_write_price(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            bot.load_env_file(bot.BASE_DIR / "instances/gpt-astra.env.example")
            self.assertAlmostEqual(bot.llm_usage_cost_usd({
                "input_tokens": 2000,
                "input_tokens_details": {"cache_write_tokens": 2000},
                "output_tokens": 400,
            }), 0.036)
            self.assertAlmostEqual(bot.llm_usage_cost_usd({
                "input_tokens": 2000,
                "input_tokens_details": {"cached_tokens": 1000, "cache_write_tokens": 500},
                "output_tokens": 400,
                "output_tokens_details": {"reasoning_tokens": 300},
            }), 0.0254)

    def test_sol_62_cache_writes_use_the_standard_write_rate(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            bot.load_env_file(bot.BASE_DIR / "instances/gpt56-sol.env.example")
            self.assertAlmostEqual(bot.llm_usage_cost_usd({
                "input_tokens": 2000,
                "input_tokens_details": {"cached_tokens": 1000, "cache_write_tokens": 500},
                "output_tokens": 400,
            }), 0.00635)

    def test_cache_write_tokens_are_clamped_and_invalid_counts_ignored(self) -> None:
        usage = {"input_tokens": 100, "input_tokens_details": {"cached_tokens": 80, "cache_write_tokens": 500}}
        self.assertEqual(bot.llm_cache_write_input_tokens(usage), 20)
        usage["input_tokens_details"]["cached_tokens"] = 200
        self.assertEqual(bot.llm_cache_write_input_tokens(usage), 0)
        for invalid in (True, -5, "invalid", None):
            with self.subTest(invalid=invalid):
                usage["input_tokens_details"] = {"cache_write_tokens": invalid}
                self.assertEqual(bot.llm_cache_write_input_tokens(usage), 0)

    def test_cache_write_price_defaults_to_input_for_existing_configs(self) -> None:
        with mock.patch.dict(os.environ, {
            "LLM_INPUT_USD_PER_MILLION_TOKENS": "10",
            "LLM_CACHED_INPUT_USD_PER_MILLION_TOKENS": "1",
            "LLM_OUTPUT_USD_PER_MILLION_TOKENS": "50",
        }, clear=True):
            self.assertEqual(bot.llm_cache_write_input_usd_per_million_tokens(), 10)
            self.assertAlmostEqual(bot.llm_usage_cost_usd({
                "input_tokens": 2000, "input_tokens_details": {"cache_write_tokens": 2000}, "output_tokens": 400,
            }), 0.04)

    def test_cache_write_usage_maps_to_existing_backend_creation_field(self) -> None:
        usage = {"input_tokens": 2000, "input_tokens_details": {"cached_tokens": 500, "cache_write_tokens": 1000}, "output_tokens": 400}
        with mock.patch.dict(os.environ, {}, clear=True):
            bot.load_env_file(bot.BASE_DIR / "instances/gpt-astra.env.example")
            with mock.patch.object(bot, "report_model_usage") as report:
                bot.log_llm_usage(game_id="fixture", model="gpt-6.3-astra", payload={"usage": usage})
        self.assertEqual(report.call_args.args[0]["model"], "gpt-6.3-astra")
        self.assertEqual(report.call_args.args[0]["cache_creation_input_tokens"], 1000)
        self.assertAlmostEqual(report.call_args.args[0]["cost_usd"], 0.0302)
        self.assertNotIn("cache_write_input_tokens", report.call_args.args[0])

    def test_astra_reservation_covers_writes_and_settlement_charges_actual_usage(self) -> None:
        payload = {"model": "gpt-6.3-astra", "input": "x" * 5000, "max_output_tokens": 32768}
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(os.environ, {}, clear=True):
                bot.load_env_file(bot.BASE_DIR / "instances/gpt-astra.env.example")
                os.environ["OPENAI_MONTHLY_BUDGET_STATE_PATH"] = str(Path(tmp) / "openai.json")
                budget = bot.reserve_direct_openai_request(payload)
                expected = bot.estimate_request_cost_upper_bound_usd(
                    payload, input_usd_per_million_tokens=10, output_usd_per_million_tokens=40,
                    maximum_output_tokens=32768,
                )
                old_maximum = bot.estimate_request_cost_upper_bound_usd(
                    payload, input_usd_per_million_tokens=8, output_usd_per_million_tokens=40,
                    maximum_output_tokens=32768,
                )
                self.assertIsNotNone(budget)
                self.assertAlmostEqual(budget[1].amount_microusd / 1_000_000, expected, places=5)
                self.assertGreater(budget[1].amount_microusd / 1_000_000, old_maximum)
                snapshot = bot.settle_direct_openai_request(budget, {"usage": {
                    "input_tokens": 2000, "input_tokens_details": {"cache_write_tokens": 2000}, "output_tokens": 400,
                }})
                self.assertAlmostEqual(snapshot.spent_usd, 0.036)
                self.assertEqual(snapshot.reserved_usd, 0)
                self.assertEqual(snapshot.limit_usd, 18)

    def test_choose_ranked_actions_is_stateless(self) -> None:
        state = {
            "rule_variant": "berkeley_any",
            "your_color": "white",
            "turn": "white",
            "move_number": 3,
            "your_fen": "fen",
            "possible_actions": ["move"],
            "allowed_moves": ["e2e4"],
            "material_summary": {
                "white": {"pieces_remaining": 16, "pawns_captured": None},
                "black": {"pieces_remaining": 16, "pawns_captured": None},
            },
            "scoresheet": {"viewer_color": "white", "turns": []},
        }
        raw_response = {
            "id": "chatcmpl_1",
            "choices": [{"message": {"content": json.dumps({"m": ["e2e4"]})}}],
            "usage": {"prompt_tokens": 100, "prompt_tokens_details": {"cached_tokens": 50}, "completion_tokens": 20},
        }
        with mock.patch.dict("os.environ", {"LLM_API_KEY": "test-key", "LLM_MODEL": "provider/model"}, clear=False):
            with mock.patch.object(bot, "call_llm", return_value=raw_response) as call_llm:
                decisions, source, response_id = bot.choose_ranked_actions(
                    state,
                    game_id="gid1",
                    conversation={"response_id": "old-response"},
                )

        self.assertEqual(decisions, [{"action": "move", "uci": "e2e4"}])
        self.assertEqual(source, "model")
        self.assertIsNone(response_id)
        self.assertNotIn("previous_response_id", call_llm.call_args.kwargs)
        self.assertNotIn("prompt_cache_key", call_llm.call_args.kwargs)
        self.assertIn("\"fen\":\"fen\"", call_llm.call_args.kwargs["user_prompt"])
        self.assertNotIn("private_board_fen", call_llm.call_args.kwargs["user_prompt"])

    def test_choose_ranked_actions_logs_usage_before_parse_failure(self) -> None:
        state = {
            "rule_variant": "berkeley_any",
            "your_color": "white",
            "turn": "white",
            "move_number": 3,
            "your_fen": "fen",
            "possible_actions": ["move"],
            "allowed_moves": ["e2e4"],
            "scoresheet": {"viewer_color": "white", "turns": []},
        }
        raw_response = {
            "id": "chatcmpl_1",
            "choices": [{"message": {"content": "not json"}}],
            "usage": {
                "prompt_tokens": 1000,
                "prompt_tokens_details": {"cached_tokens": 400},
                "completion_tokens": 20,
            },
        }

        with mock.patch.dict(
            "os.environ",
            {
                "LLM_API_KEY": "test-key",
                "LLM_MODEL": "provider/model",
                "LLM_INPUT_USD_PER_MILLION_TOKENS": "0.20",
                "LLM_CACHED_INPUT_USD_PER_MILLION_TOKENS": "0.02",
                "LLM_OUTPUT_USD_PER_MILLION_TOKENS": "1.25",
            },
            clear=False,
        ):
            with mock.patch.object(bot, "call_llm", return_value=raw_response):
                with self.assertLogs(bot.logger, level="INFO") as logs:
                    decisions, source, response_id = bot.choose_ranked_actions(state, game_id="gid1")

        self.assertEqual(decisions, [{"action": "move", "uci": "e2e4"}])
        self.assertEqual(source, "fallback")
        self.assertIsNone(response_id)
        log_output = "\n".join(logs.output)
        self.assertIn("provider=openrouter", log_output)
        self.assertIn("response_id=chatcmpl_1", log_output)
        self.assertIn("input_tokens=1000", log_output)
        self.assertIn("cached_input_tokens=400", log_output)
        self.assertIn("output_tokens=20", log_output)
        self.assertIn("cost_usd=0.000153", log_output)

    def test_choose_ranked_actions_falls_back_when_model_request_fails(self) -> None:
        state = {
            "rule_variant": "berkeley_any",
            "your_color": "white",
            "turn": "white",
            "move_number": 3,
            "your_fen": "fen",
            "possible_actions": ["move"],
            "allowed_moves": ["e2e4"],
            "scoresheet": {"viewer_color": "white", "turns": []},
        }

        with mock.patch.dict("os.environ", {"LLM_API_KEY": "test-key", "LLM_MODEL": "provider/model"}, clear=False):
            with mock.patch.object(bot, "call_llm", side_effect=bot.requests.RequestException("boom")):
                decisions, source, response_id = bot.choose_ranked_actions(state, game_id="gid1")

        self.assertEqual(decisions, [{"action": "move", "uci": "e2e4"}])
        self.assertEqual(source, "fallback")
        self.assertIsNone(response_id)

    def test_new_recent_items_returns_only_suffix_delta(self) -> None:
        previous = ["Turn 1 white: Move complete", "Turn 1 black: Illegal move"]
        current = [
            "Turn 1 white: Move complete",
            "Turn 1 black: Illegal move",
            "Turn 2 white: Has pawn captures",
        ]
        self.assertEqual(bot.new_recent_items(previous, current), ["Turn 2 white: Has pawn captures"])

    def test_scoresheet_digest_changes_with_content(self) -> None:
        digest_a = bot.scoresheet_digest({"viewer_color": "white", "turns": []})
        digest_b = bot.scoresheet_digest({"viewer_color": "white", "turns": [{"turn": 1, "white": [], "black": []}]})
        self.assertNotEqual(digest_a, digest_b)

    def test_summarize_scoresheet_turns_returns_lines(self) -> None:
        lines = bot.summarize_scoresheet_turns(
            {
                "viewer_color": "white",
                "turns": [{"turn": 1, "white": [{"message": "Move attempt — Move complete"}], "black": []}],
            },
            max_turns=12,
        )
        self.assertTrue(isinstance(lines, list))
        self.assertTrue(any("Move attempt" in line for line in lines))

    def test_should_create_lobby_game_when_under_cap_and_no_waiting_game(self) -> None:
        self.assertFalse(bot.should_create_lobby_game([]))
        with mock.patch.dict("os.environ", {"KRIEGSPIEL_AUTO_CREATE_LOBBY_GAME": "true"}):
            self.assertTrue(bot.should_create_lobby_game([]))
            self.assertFalse(bot.should_create_lobby_game([{"state": "active"}]))

    def test_should_not_create_lobby_game_when_waiting_game_exists(self) -> None:
        games = [{"state": "active"}, {"state": "waiting"}]
        self.assertFalse(bot.should_create_lobby_game(games))

    def test_should_not_create_lobby_game_when_active_cap_is_reached(self) -> None:
        games = [{"state": "active"} for _ in range(5)]
        self.assertFalse(bot.should_create_lobby_game(games))

    def test_lobby_create_cooldown_uses_tier_and_override(self) -> None:
        with mock.patch.dict("os.environ", {"KRIEGSPIEL_LLM_BOT_TIER": "T4"}, clear=False):
            self.assertEqual(bot.lobby_create_cooldown_seconds(), 21600)
        with mock.patch.dict(
            "os.environ",
            {"KRIEGSPIEL_LLM_BOT_TIER": "T4", "KRIEGSPIEL_AUTO_CREATE_COOLDOWN_SECONDS": "7200"},
            clear=False,
        ):
            self.assertEqual(bot.lobby_create_cooldown_seconds(), 7200)

    def test_can_create_lobby_game_uses_create_cooldown(self) -> None:
        with mock.patch.dict("os.environ", {"KRIEGSPIEL_LLM_BOT_TIER": "T3"}, clear=False):
            with mock.patch.object(bot, "load_state", return_value={"last_lobby_game_created_at": 100}):
                self.assertFalse(bot.can_create_lobby_game(now=10899))
                self.assertTrue(bot.can_create_lobby_game(now=10900))

    def test_maybe_create_lobby_game_records_creation(self) -> None:
        saved_states = []
        with mock.patch.dict("os.environ", {"KRIEGSPIEL_AUTO_CREATE_LOBBY_GAME": "true"}, clear=False):
            with mock.patch.object(bot, "load_state", return_value={}):
                with mock.patch.object(bot, "save_state", side_effect=saved_states.append):
                    with mock.patch.object(bot.time, "time", return_value=4000.0):
                        with mock.patch.object(bot, "get_json", return_value={"games": []}):
                            with mock.patch.object(
                                bot,
                                "post_json",
                                return_value={"game_id": "g1", "game_code": "ABC123"},
                            ) as post_json:
                                self.assertTrue(bot.maybe_create_lobby_game([]))

        post_json.assert_called_once_with("/game/create", bot.create_payload())
        self.assertEqual(saved_states[-1]["last_lobby_game_created_at"], 4000.0)

    def test_open_bot_lobby_candidates_only_include_other_bot_waiting_games(self) -> None:
        with mock.patch.dict("os.environ", {"KRIEGSPIEL_BOT_USERNAME": "openrouterbot"}):
            candidates = bot.open_bot_lobby_candidates(
                [
                    {
                        "game_code": "BOT123",
                        "created_by": "randobot",
                        "rule_variant": "berkeley_any",
                    },
                    {
                        "game_code": "SELF12",
                        "created_by": "openrouterbot",
                        "rule_variant": "berkeley_any",
                    },
                    {
                        "game_code": "HUM123",
                        "created_by": "fil",
                        "rule_variant": "berkeley_any",
                    },
                ],
                profile_lookup=lambda username: {"role": "bot" if username == "randobot" else "user"},
            )

        self.assertEqual([game["game_code"] for game in candidates], ["BOT123"])

    def test_open_bot_lobby_candidates_respect_supported_rule_variants(self) -> None:
        with mock.patch.dict("os.environ", {"KRIEGSPIEL_BOT_USERNAME": "openrouterbot", "KRIEGSPIEL_SUPPORTED_RULE_VARIANTS": "berkeley,berkeley_any"}):
            candidates = bot.open_bot_lobby_candidates(
                [
                    {"game_code": "BER123", "created_by": "randobot", "rule_variant": "berkeley"},
                    {"game_code": "ANY123", "created_by": "randobot", "rule_variant": "berkeley_any"},
                    {"game_code": "CIN123", "created_by": "randobot", "rule_variant": "cincinnati"},
                ],
                profile_lookup=lambda username: {"role": "bot"},
            )

        self.assertEqual([game["game_code"] for game in candidates], ["BER123", "ANY123", "CIN123"])

    def test_choose_bot_game_to_join_returns_candidate(self) -> None:
        games = [{"game_code": "BOT123", "created_by": "randobot", "rule_variant": "berkeley_any"}]

        with mock.patch.dict("os.environ", {"KRIEGSPIEL_BOT_USERNAME": "openrouterbot"}):
            with mock.patch.object(bot.random, "choice", side_effect=lambda items: items[0]):
                with mock.patch.object(bot, "get_public_user", return_value={"role": "bot"}):
                    self.assertEqual(bot.choose_bot_game_to_join(games, rng=bot.random)["game_code"], "BOT123")

    def test_maybe_join_bot_lobby_game_samples_once_per_cooldown_window(self) -> None:
        games = []
        open_games = [{"game_code": "BOT123", "created_by": "randobot", "rule_variant": "berkeley_any"}]

        with mock.patch.object(bot, "get_json", return_value={"games": open_games}):
            with mock.patch.object(bot, "get_public_user", return_value={"role": "bot"}):
                with mock.patch.object(bot, "load_state", return_value={"last_bot_game_join_attempt_at": 0}):
                    saved_states = []
                    with mock.patch.object(bot, "save_state", side_effect=saved_states.append):
                        with mock.patch.object(bot.random, "choice", side_effect=lambda items: items[0]):
                            with mock.patch.object(bot.random, "random", return_value=0.5):
                                with mock.patch.object(bot, "post_json") as post_json:
                                    self.assertFalse(bot.maybe_join_bot_lobby_game(games, rng=bot.random))
                                    post_json.assert_not_called()
                        self.assertEqual(len(saved_states), 1)

    def test_maybe_join_bot_lobby_game_records_sample_even_without_candidate(self) -> None:
        games = []

        with mock.patch.object(bot, "get_json", return_value={"games": []}):
            with mock.patch.object(bot, "load_state", return_value={"last_bot_game_join_attempt_at": 0}):
                saved_states = []
                with mock.patch.object(bot, "save_state", side_effect=saved_states.append):
                    with mock.patch.object(bot, "post_json") as post_json:
                        self.assertFalse(bot.maybe_join_bot_lobby_game(games, rng=bot.random))
                        post_json.assert_not_called()

        self.assertEqual(len(saved_states), 1)

    def test_maybe_join_bot_lobby_game_skips_open_sample_during_cooldown(self) -> None:
        games = []

        with mock.patch.object(bot, "load_state", return_value={"last_bot_game_join_attempt_at": 100}):
            with mock.patch.object(bot.time, "time", return_value=130):
                with mock.patch.object(bot, "get_json") as get_json:
                    self.assertFalse(bot.maybe_join_bot_lobby_game(games, rng=bot.random))
                    get_json.assert_not_called()

    def test_can_attempt_bot_join_uses_ten_minute_cooldown(self) -> None:
        with mock.patch.object(bot, "load_state", return_value={"last_bot_game_join_attempt_at": 100}):
            self.assertFalse(bot.can_attempt_bot_join(now=699))
            self.assertTrue(bot.can_attempt_bot_join(now=700))

    def test_bot_game_pick_probability_uses_tier_defaults(self) -> None:
        cases = [
            ("T2", 0.0010),
            ("tier3", 0.0005),
            ("4", 0.0002),
            ("t5", 0.0001),
            ("unknown", bot.DEFAULT_BOT_GAME_PICK_PROBABILITY),
        ]
        for tier, expected in cases:
            with self.subTest(tier=tier):
                with mock.patch.dict("os.environ", {"KRIEGSPIEL_LLM_BOT_TIER": tier}, clear=True):
                    self.assertEqual(bot.bot_game_pick_probability(), expected)

    def test_bot_game_pick_probability_allows_clamped_env_override(self) -> None:
        with mock.patch.dict(
            "os.environ",
            {"KRIEGSPIEL_LLM_BOT_TIER": "T3", "KRIEGSPIEL_BOT_GAME_PICK_PROBABILITY": "0.25"},
            clear=True,
        ):
            self.assertEqual(bot.bot_game_pick_probability(), 0.25)
        with mock.patch.dict("os.environ", {"BOT_GAME_PICK_PROBABILITY": "2"}, clear=True):
            self.assertEqual(bot.bot_game_pick_probability(), 1.0)
        with mock.patch.dict("os.environ", {"BOT_GAME_PICK_PROBABILITY": "not-a-number"}, clear=True):
            self.assertEqual(bot.bot_game_pick_probability(), bot.DEFAULT_BOT_GAME_PICK_PROBABILITY)

    def test_maybe_join_bot_lobby_game_joins_when_probability_hits(self) -> None:
        games = []
        open_games = [{"game_code": "BOT123", "created_by": "randobot", "rule_variant": "berkeley_any"}]

        with mock.patch.dict(
            "os.environ",
            {"LLM_API_KEY": "test-key", "KRIEGSPIEL_BOT_GAME_PICK_PROBABILITY": "0.01"},
            clear=False,
        ):
            with mock.patch.object(bot, "get_json", return_value={"games": open_games}):
                with mock.patch.object(bot, "get_public_user", return_value={"role": "bot"}):
                    with mock.patch.object(bot, "load_state", return_value={"last_bot_game_join_attempt_at": 0}):
                        with mock.patch.object(bot, "save_state"):
                            with mock.patch.object(bot.random, "choice", side_effect=lambda items: items[0]):
                                with mock.patch.object(bot.random, "random", return_value=0.0005):
                                    with mock.patch.object(bot, "llm_preflight_status", return_value=(True, "ok")):
                                        with mock.patch.object(bot, "post_json", return_value={"game_id": "g1", "game_code": "BOT123"}) as post_json:
                                            self.assertTrue(bot.maybe_join_bot_lobby_game(games, rng=bot.random))
                                            post_json.assert_called_once_with("/game/join/BOT123")

    def test_should_not_join_bot_lobby_game_when_active_cap_reached(self) -> None:
        games = [{"state": "active"} for _ in range(5)]
        self.assertFalse(bot.should_join_bot_lobby_game(games))

    def test_has_own_waiting_game_detects_existing_lobby(self) -> None:
        with mock.patch.dict("os.environ", {"KRIEGSPIEL_BOT_USERNAME": "openrouterbot"}):
            self.assertTrue(bot.has_own_waiting_game([{"game_code": "ABC123", "created_by": "openrouterbot"}]))
            self.assertFalse(bot.has_own_waiting_game([{"game_code": "XYZ789", "created_by": "randobot"}]))

    def test_openrouter_preflight_uses_free_key_status_and_caches_success(self) -> None:
        response = mock.Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {"data": {"limit_remaining": 12.5}}
        with mock.patch.dict(
            "os.environ",
            {"LLM_PROVIDER": "openrouter", "LLM_API_KEY": "test-key", "LLM_MODEL": "provider/model"},
            clear=False,
        ):
            with mock.patch.object(bot, "http_get", return_value=response) as get:
                with mock.patch.object(bot, "http_post") as post:
                    self.assertEqual(bot.llm_preflight_status(), (True, "ok"))
                    self.assertEqual(bot.llm_preflight_status(), (True, "ok"))

        get.assert_called_once()
        self.assertTrue(get.call_args.args[0].endswith("/key"))
        self.assertEqual(get.call_args.kwargs["headers"]["Authorization"], "Bearer test-key")
        post.assert_not_called()

    def test_openrouter_preflight_rejects_exhausted_key_limit(self) -> None:
        response = mock.Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {"data": {"limit_remaining": 0}}
        with mock.patch.dict(
            "os.environ",
            {"LLM_PROVIDER": "openrouter", "LLM_API_KEY": "test-key", "LLM_MODEL": "provider/model"},
            clear=False,
        ):
            with mock.patch.object(bot, "http_get", return_value=response):
                self.assertEqual(bot.llm_preflight_status(), (False, "openrouter_key_limit_exhausted"))

    def test_openrouter_preflight_requires_two_dollars_remaining(self) -> None:
        response = mock.Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {"data": {"limit_remaining": 1.999999}}
        with mock.patch.dict(
            "os.environ",
            {"LLM_PROVIDER": "openrouter", "LLM_API_KEY": "test-key", "LLM_MODEL": "provider/model"},
            clear=False,
        ):
            with mock.patch.object(bot, "http_get", return_value=response):
                self.assertEqual(bot.llm_preflight_status(), (False, "openrouter_key_limit_below_minimum"))

        bot._LLM_PREFLIGHT_CACHE.update({"ready": None, "expires_at": 0.0, "reason": "unchecked"})
        response.json.return_value = {"data": {"limit_remaining": 2}}
        with mock.patch.dict(
            "os.environ",
            {"LLM_PROVIDER": "openrouter", "LLM_API_KEY": "test-key", "LLM_MODEL": "provider/model"},
            clear=False,
        ):
            with mock.patch.object(bot, "http_get", return_value=response):
                self.assertEqual(bot.llm_preflight_status(), (True, "ok"))

    def test_non_openrouter_preflight_keeps_completion_probe(self) -> None:
        response = mock.Mock()
        response.raise_for_status.return_value = None
        with mock.patch.dict(
            "os.environ",
            {"LLM_PROVIDER": "custom", "LLM_API_KEY": "test-key", "LLM_MODEL": "provider/model"},
            clear=False,
        ):
            with mock.patch.object(bot, "http_post", return_value=response) as post:
                self.assertEqual(bot.llm_preflight_status(), (True, "ok"))

        self.assertTrue(post.call_args.args[0].endswith("/chat/completions"))
        self.assertEqual(post.call_args.kwargs["json"]["messages"][0]["role"], "system")
        self.assertGreaterEqual(post.call_args.kwargs["json"]["max_tokens"], 16)

    def test_direct_openai_preflight_uses_free_model_metadata(self) -> None:
        response = mock.Mock()
        response.raise_for_status.return_value = None
        with mock.patch.dict(
            "os.environ",
            {
                "LLM_API_KEY": "test-key",
                "LLM_PROVIDER": "openai",
                "LLM_API_BASE": "https://api.openai.com/v1",
                "LLM_MODEL": "gpt-5.6-luna",
                "LLM_MAX_TOKENS_PARAMETER": "max_completion_tokens",
                "LLM_REASONING_EFFORT": "none",
            },
            clear=False,
        ):
            with mock.patch.object(bot, "openai_monthly_budget_status", return_value=(True, "ok", None)):
                with mock.patch.object(bot, "http_get", return_value=response) as get:
                    with mock.patch.object(bot, "http_post") as post:
                        self.assertEqual(bot.llm_preflight_status(), (True, "ok"))

        self.assertEqual(get.call_args.args[0], "https://api.openai.com/v1/models/gpt-5.6-luna")
        post.assert_not_called()

    def test_direct_openai_responses_instance_uses_free_model_metadata(self) -> None:
        response = mock.Mock()
        response.raise_for_status.return_value = None
        with mock.patch.dict(
            "os.environ",
            {
                "LLM_API_KEY": "test-key",
                "LLM_PROVIDER": "openai",
                "LLM_MODEL": "gpt-5.5-pro",
                "LLM_API_BASE": "https://api.openai.com/v1",
                "LLM_WIRE_API": "responses",
                "LLM_REASONING_EFFORT": "none",
            },
            clear=False,
        ):
            with mock.patch.object(bot, "openai_monthly_budget_status", return_value=(True, "ok", None)):
                with mock.patch.object(bot, "http_get", return_value=response) as get:
                    with mock.patch.object(bot, "http_post") as post:
                        self.assertEqual(bot.llm_preflight_status(), (True, "ok"))

        self.assertEqual(get.call_args.args[0], "https://api.openai.com/v1/models/gpt-5.5-pro")
        post.assert_not_called()

    def test_direct_openai_preflight_rejects_exhausted_monthly_budget_without_provider_request(self) -> None:
        with mock.patch.dict(
            "os.environ",
            {"LLM_API_KEY": "test-key", "LLM_PROVIDER": "openai", "LLM_MODEL": "gpt-5.6-luna"},
            clear=False,
        ):
            with mock.patch.object(
                bot,
                "openai_monthly_budget_status",
                return_value=(False, "openai_monthly_budget_exhausted", None),
            ):
                with mock.patch.object(bot, "http_get") as get:
                    self.assertEqual(bot.llm_preflight_status(), (False, "openai_monthly_budget_exhausted"))
        get.assert_not_called()

    def test_direct_openai_call_settles_shared_monthly_budget_from_usage(self) -> None:
        response = mock.Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {
            "id": "chatcmpl_1",
            "usage": {"prompt_tokens": 1000, "completion_tokens": 100},
        }
        with tempfile.TemporaryDirectory() as tmp:
            state_path = Path(tmp) / "openai.json"
            with mock.patch.dict(
                "os.environ",
                {
                    "LLM_API_KEY": "test-key",
                    "LLM_PROVIDER": "openai",
                    "LLM_MODEL": "gpt-test",
                    "LLM_INPUT_USD_PER_MILLION_TOKENS": "2",
                    "LLM_OUTPUT_USD_PER_MILLION_TOKENS": "10",
                    "OPENAI_MONTHLY_BUDGET_USD": "18",
                    "OPENAI_MONTHLY_BUDGET_STATE_PATH": str(state_path),
                },
                clear=False,
            ):
                with mock.patch.object(bot, "http_post", return_value=response):
                    bot.call_llm(system_prompt="system", user_prompt="user")
                snapshot = bot.openai_monthly_budget_ledger().status()

        self.assertAlmostEqual(snapshot.spent_usd, 0.003)
        self.assertAlmostEqual(snapshot.reserved_usd, 0)

    def test_direct_openai_call_does_not_run_when_monthly_budget_is_exhausted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(
                "os.environ",
                {
                    "LLM_API_KEY": "test-key",
                    "LLM_PROVIDER": "openai",
                    "LLM_MODEL": "gpt-test",
                    "LLM_INPUT_USD_PER_MILLION_TOKENS": "2",
                    "LLM_OUTPUT_USD_PER_MILLION_TOKENS": "10",
                    "OPENAI_MONTHLY_BUDGET_USD": "0",
                    "OPENAI_MONTHLY_BUDGET_STATE_PATH": str(Path(tmp) / "openai.json"),
                },
                clear=False,
            ):
                with mock.patch.object(bot, "report_model_availability"):
                    with mock.patch.object(bot, "http_post") as post:
                        with self.assertRaisesRegex(bot.ProviderBudgetExhausted, "openai_monthly_budget_exhausted"):
                            bot.call_llm(system_prompt="system", user_prompt="user")
        post.assert_not_called()

    def test_call_llm_posts_chat_completion_with_json_schema(self) -> None:
        response = mock.Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {"id": "chatcmpl_1"}

        with mock.patch.dict(
            "os.environ",
            {
                "LLM_API_KEY": "test-key",
                "LLM_MODEL": "provider/model",
                "LLM_API_BASE": "https://llm.example/v1",
                "LLM_MAX_OUTPUT_TOKENS": "321",
                "LLM_HTTP_REFERER": "https://kriegspiel.org",
                "LLM_X_OPENROUTER_TITLE": "Kriegspiel",
            },
            clear=False,
        ):
            with mock.patch.object(bot, "http_post", return_value=response) as post:
                self.assertEqual(bot.call_llm(system_prompt="system", user_prompt="user"), {"id": "chatcmpl_1"})

        self.assertEqual(post.call_args.args[0], "https://llm.example/v1/chat/completions")
        headers = post.call_args.kwargs["headers"]
        self.assertEqual(headers["Authorization"], "Bearer test-key")
        self.assertEqual(headers["HTTP-Referer"], "https://kriegspiel.org")
        self.assertEqual(headers["X-OpenRouter-Title"], "Kriegspiel")
        payload = post.call_args.kwargs["json"]
        self.assertEqual(payload["model"], "provider/model")
        self.assertEqual(payload["messages"], [{"role": "system", "content": "system"}, {"role": "user", "content": "user"}])
        self.assertEqual(payload["max_tokens"], 321)
        self.assertEqual(payload["response_format"]["type"], "json_schema")
        self.assertEqual(payload["response_format"]["json_schema"]["name"], bot.ACTION_SCHEMA_NAME)

    def test_call_llm_can_use_responses_api_with_json_schema(self) -> None:
        response = mock.Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {"id": "resp_1"}

        with mock.patch.dict(
            "os.environ",
            {
                "LLM_API_KEY": "test-key",
                "LLM_MODEL": "gpt-5.5-pro",
                "LLM_API_BASE": "https://api.openai.com/v1",
                "LLM_WIRE_API": "responses",
                "LLM_MAX_OUTPUT_TOKENS": "2048",
                "LLM_REASONING_EFFORT": "none",
            },
            clear=False,
        ):
            with mock.patch.object(bot, "http_post", return_value=response) as post:
                self.assertEqual(bot.call_llm(system_prompt="system", user_prompt="user"), {"id": "resp_1"})

        self.assertEqual(post.call_args.args[0], "https://api.openai.com/v1/responses")
        payload = post.call_args.kwargs["json"]
        self.assertEqual(payload["model"], "gpt-5.5-pro")
        self.assertEqual(payload["instructions"], "system")
        self.assertEqual(payload["input"], "user")
        self.assertEqual(payload["max_output_tokens"], 2048)
        self.assertEqual(payload["reasoning"], {"effort": "none"})
        self.assertEqual(payload["text"]["format"]["type"], "json_schema")
        self.assertEqual(payload["text"]["format"]["name"], bot.ACTION_SCHEMA_NAME)
        self.assertEqual(payload["text"]["format"]["schema"], bot.action_schema()["schema"])
        self.assertTrue(payload["text"]["format"]["strict"])
        self.assertNotIn("messages", payload)
        self.assertNotIn("response_format", payload)

    def test_call_llm_can_use_max_completion_tokens_for_direct_openai(self) -> None:
        env = {"LLM_PROVIDER": "openai", "LLM_MODEL": "gpt-5.5", "LLM_MAX_OUTPUT_TOKENS": "2048", "LLM_MAX_TOKENS_PARAMETER": "max_completion_tokens", "LLM_REASONING_EFFORT": "NONE"}
        with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(bot, "post_llm_request", return_value={}) as post:
            bot.call_llm(system_prompt="system", user_prompt="user")
        payload = post.call_args.args[1]
        self.assertEqual(payload["max_completion_tokens"], 2048)
        self.assertEqual(payload["reasoning_effort"], "none")
        self.assertNotIn("reasoning", payload)
        self.assertNotIn("max_tokens", payload)

    def test_call_llm_can_opt_into_openai_tool_calls(self) -> None:
        response = mock.Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {"id": "chatcmpl_1"}

        with mock.patch.dict(
            "os.environ",
            {
                "LLM_API_KEY": "test-key",
                "LLM_MODEL": "provider/model",
                "LLM_USE_TOOLS": "true",
                "LLM_REASONING_EFFORT": "",
            },
            clear=False,
        ):
            with mock.patch.object(bot, "http_post", return_value=response) as post:
                self.assertEqual(bot.call_llm(system_prompt="system", user_prompt="user"), {"id": "chatcmpl_1"})

        payload = post.call_args.kwargs["json"]
        self.assertNotIn("reasoning_effort", payload)
        self.assertNotIn("response_format", payload)
        self.assertEqual(payload["tool_choice"], {"type": "function", "function": {"name": bot.ACTION_SCHEMA_NAME}})
        self.assertEqual(payload["tools"][0]["type"], "function")
        self.assertEqual(payload["tools"][0]["function"]["name"], bot.ACTION_SCHEMA_NAME)
        self.assertEqual(payload["tools"][0]["function"]["parameters"], bot.action_schema()["schema"])
        self.assertTrue(payload["tools"][0]["function"]["strict"])

    def test_call_llm_can_use_responses_api_with_function_tools(self) -> None:
        response = mock.Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {"id": "resp_1"}

        with mock.patch.dict(
            "os.environ",
            {
                "LLM_API_KEY": "test-key",
                "LLM_MODEL": "gpt-5.5-pro",
                "LLM_WIRE_API": "responses",
                "LLM_USE_TOOLS": "true",
                "LLM_REASONING_EFFORT": "",
            },
            clear=False,
        ):
            with mock.patch.object(bot, "http_post", return_value=response) as post:
                self.assertEqual(bot.call_llm(system_prompt="system", user_prompt="user"), {"id": "resp_1"})

        payload = post.call_args.kwargs["json"]
        self.assertNotIn("text", payload)
        self.assertNotIn("reasoning", payload)
        self.assertEqual(payload["tool_choice"], {"type": "function", "name": bot.ACTION_SCHEMA_NAME})
        self.assertEqual(payload["tools"][0]["type"], "function")
        self.assertEqual(payload["tools"][0]["name"], bot.ACTION_SCHEMA_NAME)
        self.assertEqual(payload["tools"][0]["parameters"], bot.action_schema()["schema"])
        self.assertTrue(payload["tools"][0]["strict"])

    def test_call_llm_can_set_reasoning_effort_for_tool_calls(self) -> None:
        response = mock.Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {"id": "chatcmpl_1"}

        with mock.patch.dict(
            "os.environ",
            {
                "LLM_API_KEY": "test-key",
                "LLM_MODEL": "gpt-5.6-sol",
                "LLM_USE_TOOLS": "true",
                "LLM_REASONING_EFFORT": "none",
            },
            clear=False,
        ):
            with mock.patch.object(bot, "http_post", return_value=response) as post:
                self.assertEqual(bot.call_llm(system_prompt="system", user_prompt="user"), {"id": "chatcmpl_1"})

        payload = post.call_args.kwargs["json"]
        self.assertEqual(payload["reasoning"], {"effort": "none"})
        self.assertNotIn("response_format", payload)
        self.assertEqual(payload["tools"][0]["function"]["name"], bot.ACTION_SCHEMA_NAME)

    def test_refreshed_instance_templates_send_compatible_action_requests(self) -> None:
        state = {"possible_actions": ["move"], "allowed_moves": ["e2e4"]}
        for instance, model, tier, wire_api, effort, max_tokens in (
            ("gpt56-luna", "gpt-6-luna", "T2", "responses", "xhigh", 32768),
            ("gpt56-sol", "gpt-6.2-sol", "T4", "responses", "xhigh", 32768),
            ("gpt56-terra", "gpt-6.1-terra", "T3", "responses", "xhigh", 32768),
            ("gpt-astra", "gpt-6.3-astra", "T5", "responses", "xhigh", 32768),
            ("muse-glimmer", "meta/muse-glimmer-30b", "T2", "chat_completions", "xhigh", 16384),
            ("muse-spark", "meta/muse-spark-1.3", "T3", "chat_completions", "xhigh", 65536),
            ("grok45", "x-ai/grok-4.7", "T4", "chat_completions", "xhigh", 32768),
            ("gemini35-flash", "google/gemini-3.8-flash", "T3", "chat_completions", "medium", 32768),
            ("qwen36-flash", "qwen/qwen3.8-flash", "T3", "chat_completions", "", 32768),
        ):
            with self.subTest(instance=instance):
                response = mock.Mock()
                response.raise_for_status.return_value = None
                if wire_api == "responses":
                    response.json.return_value = {"output": [{"type": "function_call", "name": bot.ACTION_SCHEMA_NAME, "arguments": '{"m":["e2e4"]}'}]}
                elif instance == "qwen36-flash":
                    response.json.return_value = {"choices": [{"message": {"content": '{"m":["e2e4"]}'}}]}
                else:
                    response.json.return_value = {"choices": [{"message": {"tool_calls": [{"type": "function", "function": {"name": bot.ACTION_SCHEMA_NAME, "arguments": '{"m":["e2e4"]}'}}]}}]}
                with mock.patch.dict("os.environ", {}, clear=True):
                    bot.load_env_file(bot.BASE_DIR / "instances" / f"{instance}.env.example")
                    os.environ["LLM_API_KEY"] = "test-key"
                    self.assertEqual(os.environ["KRIEGSPIEL_LLM_BOT_TIER"], tier)
                    if instance == "gpt56-terra":
                        self.assertEqual(bot.bot_game_pick_probability(), 0.0005)
                        self.assertEqual(bot.lobby_create_cooldown_seconds(), 10800)
                    with mock.patch.object(bot, "reserve_direct_openai_request", return_value=None):
                        with mock.patch.object(bot, "settle_direct_openai_request", return_value=None):
                            with mock.patch.object(bot, "http_post", return_value=response) as post:
                                result = bot.call_llm(system_prompt="system", user_prompt="turn")
                payload = post.call_args.kwargs["json"]
                self.assertEqual(payload["model"], model)
                if instance == "muse-spark":
                    self.assertEqual(payload["tool_choice"], "auto")
                if instance == "qwen36-flash":
                    self.assertNotIn("tools", payload)
                    self.assertNotIn("tool_choice", payload)
                    self.assertEqual(payload["response_format"]["json_schema"]["schema"], bot.action_schema()["schema"])
                else:
                    self.assertNotIn("response_format", payload)
                self.assertNotIn("text", payload)
                if wire_api == "responses":
                    self.assertTrue(post.call_args.args[0].endswith("/responses"))
                    self.assertEqual(payload["reasoning"], {"effort": effort})
                    self.assertEqual(payload["max_output_tokens"], max_tokens)
                    if instance in {"gpt56-sol", "gpt-astra"}:
                        self.assertEqual(payload["service_tier"], "default")
                        self.assertEqual(payload["prompt_cache_options"], {"ttl": "30m"})
                    else:
                        self.assertNotIn("service_tier", payload)
                        self.assertNotIn("prompt_cache_options", payload)
                    self.assertTrue(payload["tools"][0]["strict"])
                    self.assertNotIn("messages", payload)
                else:
                    self.assertTrue(post.call_args.args[0].endswith("/chat/completions"))
                    self.assertNotIn("reasoning_effort", payload)
                    self.assertEqual(payload["reasoning"], {"enabled": True, "max_tokens": 24576} if instance == "qwen36-flash" else {"effort": effort})
                    self.assertEqual(payload.get("max_completion_tokens", payload.get("max_tokens")), max_tokens)
                    if instance != "qwen36-flash":
                        self.assertTrue(payload["tools"][0]["function"]["strict"])
                self.assertEqual(bot.normalize_ranked_decisions(bot.parse_model_decision(result), state), [{"action": "move", "uci": "e2e4"}])

    def test_astra_62_rollback_keeps_standard_cache_pricing(self) -> None:
        with mock.patch.dict(os.environ, {"LLM_MODEL": "gpt-6.2-astra"}, clear=True):
            bot.load_env_file(bot.BASE_DIR / "instances/gpt-astra.env.example")
            with mock.patch.object(bot, "post_llm_request") as post:
                bot.call_llm(system_prompt="system", user_prompt="turn")
        endpoint, payload = post.call_args.args
        self.assertEqual(endpoint, "responses")
        self.assertEqual(payload["model"], "gpt-6.2-astra")
        self.assertEqual(payload["service_tier"], "default")
        self.assertEqual(payload["prompt_cache_options"], {"ttl": "30m"})

    def test_standard_spark_automatic_tools_parse_validated_actions_on_both_wire_apis(self) -> None:
        state = {"possible_actions": ["move"], "allowed_moves": ["e2e4"]}
        for wire in ("chat_completions", "responses"):
            for text_response in (False, True):
                with self.subTest(wire=wire, text_response=text_response):
                    if wire == "responses":
                        item = {"type": "message", "content": [{"type": "output_text", "text": '{"m":["e2e4"]}'}]} if text_response else {"type": "function_call", "name": bot.ACTION_SCHEMA_NAME, "arguments": '{"m":["e2e4"]}'}
                        data = {"output": [item]}
                    else:
                        message = {"content": '{"m":["e2e4"]}'} if text_response else {"tool_calls": [{"type": "function", "function": {"name": bot.ACTION_SCHEMA_NAME, "arguments": '{"m":["e2e4"]}'}}]}
                        data = {"choices": [{"message": message}]}
                    response = mock.Mock()
                    response.json.return_value = data
                    with mock.patch.dict(os.environ, {}, clear=True):
                        bot.load_env_file(bot.BASE_DIR / "instances/muse-spark.env.example")
                        os.environ.update(LLM_API_KEY="fixture", LLM_WIRE_API=wire)
                        with mock.patch.object(bot, "http_post", return_value=response) as post:
                            result = bot.call_llm(system_prompt="system", user_prompt="turn")
                    payload = post.call_args.kwargs["json"]
                    self.assertEqual(payload["model"], "meta/muse-spark-1.3")
                    self.assertEqual(payload["tool_choice"], "auto")
                    tool = payload["tools"][0]
                    self.assertTrue(tool["strict"] if wire == "responses" else tool["function"]["strict"])
                    self.assertEqual(payload["reasoning"], {"effort": "xhigh"})
                    self.assertEqual(bot.normalize_ranked_decisions(bot.parse_model_decision(result), state), [{"action": "move", "uci": "e2e4"}])

    def test_spark_output_headroom_keeps_standard_route_reasoning_and_prices(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            bot.load_env_file(bot.BASE_DIR / "instances/muse-spark.env.example")
            self.assertEqual(bot.llm_model(), "meta/muse-spark-1.3")
            self.assertEqual(bot.llm_reasoning_effort(), "xhigh")
            self.assertEqual(bot.llm_max_output_tokens(), 65536)
            self.assertEqual(bot.llm_timeout_seconds(), 600)
            self.assertEqual(bot.llm_input_usd_per_million_tokens(), 1.25)
            self.assertEqual(bot.llm_output_usd_per_million_tokens(), 4.25)

    def test_astra_template_usage_rates_timeout_and_shared_budget(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            bot.load_env_file(bot.BASE_DIR / "instances/gpt-astra.env.example")
            self.assertEqual(os.environ["KRIEGSPIEL_BOT_USERNAME"], "llm_gpt_astra")
            self.assertEqual(os.environ["KRIEGSPIEL_LLM_BOT_TIER"], "T5")
            self.assertEqual(os.environ["OPENAI_MONTHLY_BUDGET_USD"], "18")
            self.assertEqual(bot.llm_timeout_seconds(), 600)
            self.assertEqual(bot.llm_wire_api(), "responses")
            self.assertEqual(bot.llm_max_output_tokens(), 32768)
            self.assertEqual(bot.llm_cache_write_input_usd_per_million_tokens(), 10)
            self.assertAlmostEqual(bot.llm_usage_cost_usd({
                "input_tokens": 1000, "input_tokens_details": {"cached_tokens": 200},
                "output_tokens": 400, "output_tokens_details": {"reasoning_tokens": 300},
            }), 0.02248)

    def test_model_call_semaphore_limits_concurrent_call_llm_execution(self) -> None:
        response = mock.Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {"id": "chatcmpl_1"}
        active_calls = 0
        max_active_calls = 0
        lock = threading.Lock()

        def slow_post(*args, **kwargs):  # noqa: ANN002, ANN003
            nonlocal active_calls, max_active_calls
            with lock:
                active_calls += 1
                max_active_calls = max(max_active_calls, active_calls)
            time.sleep(0.03)
            with lock:
                active_calls -= 1
            return response

        bot.configure_model_call_semaphore(2)
        errors: list[BaseException] = []

        def worker() -> None:
            try:
                bot.call_llm(system_prompt="system", user_prompt="user")
            except BaseException as exc:  # pragma: no cover - asserted below
                errors.append(exc)

        with mock.patch.dict("os.environ", {"LLM_API_KEY": "test-key", "LLM_MODEL": "provider/model"}, clear=False):
            with mock.patch.object(bot, "http_post", side_effect=slow_post):
                threads = [threading.Thread(target=worker) for _ in range(5)]
                for thread in threads:
                    thread.start()
                for thread in threads:
                    thread.join(timeout=1)

        self.assertEqual(errors, [])
        self.assertLessEqual(max_active_calls, 2)
        self.assertEqual(max_active_calls, 2)

    def test_grok_template_reports_backend_expected_openrouter_provider(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            bot.load_env_file(bot.BASE_DIR / "instances" / "grok45.env.example")
            self.assertEqual(bot.llm_model(), "x-ai/grok-4.7")
            self.assertEqual(bot.model_availability_provider(), "openrouter")
            with mock.patch.object(bot, "post_json", return_value={"ok": True}) as post_json:
                self.assertTrue(bot.report_model_availability(True, "ok"))
            post_json.assert_called_once_with(
                "/bots/availability", {"provider": "openrouter", "ready": True, "reason": "ok"},
            )

    def test_report_model_availability_posts_status_and_throttles_repeats(self) -> None:
        with mock.patch.object(bot, "post_json", return_value={"ok": True}) as post_json:
            self.assertTrue(bot.report_model_availability(False, "http_429: insufficient_quota"))
            self.assertFalse(bot.report_model_availability(False, "http_429: insufficient_quota"))
            self.assertTrue(bot.report_model_availability(True, "ok"))

        self.assertEqual(
            post_json.call_args_list,
            [
                mock.call("/bots/availability", {"provider": "openai", "ready": False, "reason": "http_429: insufficient_quota"}),
                mock.call("/bots/availability", {"provider": "openai", "ready": True, "reason": "ok"}),
            ],
        )

    def test_discovery_poll_delay_applies_bounded_jitter(self) -> None:
        rng = mock.Mock()
        rng.uniform.return_value = 11.5

        self.assertEqual(bot.discovery_poll_delay(10, 0.15, rng=rng), 11.5)
        rng.uniform.assert_called_once_with(8.5, 11.5)

        rng.reset_mock()
        rng.uniform.return_value = 0.5
        self.assertEqual(bot.discovery_poll_delay(0, -1, rng=rng), 0.5)
        rng.uniform.assert_called_once_with(0.5, 0.5)

    def test_run_loop_uses_separate_discovery_and_active_game_intervals(self) -> None:
        scheduler = mock.Mock()

        with mock.patch.object(bot, "max_concurrent_model_calls", return_value=5):
            with mock.patch.object(bot, "active_game_discovery_limit", return_value=100):
                with mock.patch.object(bot, "GameRunnerScheduler", return_value=scheduler) as scheduler_class:
                    with mock.patch.object(bot, "report_current_model_availability"):
                        with mock.patch.object(bot, "get_json", return_value={"games": []}):
                            with mock.patch.object(bot, "maybe_create_lobby_game"):
                                with mock.patch.object(bot, "maybe_join_bot_lobby_game"):
                                    with mock.patch.object(bot, "discovery_poll_delay", return_value=9.25) as delay:
                                        with mock.patch.object(bot.time, "sleep", side_effect=KeyboardInterrupt) as sleep:
                                            with mock.patch.object(bot, "close_http_session") as close_session:
                                                with self.assertRaises(KeyboardInterrupt):
                                                    bot.run_loop(
                                                        2,
                                                        discovery_poll_seconds=10,
                                                        discovery_poll_jitter_ratio=0.15,
                                                    )

        scheduler_class.assert_called_once_with(poll_seconds=2)
        scheduler.reconcile.assert_called_once_with([])
        delay.assert_called_once_with(10, 0.15)
        sleep.assert_called_once_with(9.25)
        scheduler.stop_all.assert_called_once_with()
        close_session.assert_called_once_with()

    @mock.patch.object(bot, "post_json")
    def test_runner_scheduler_starts_one_runner_per_game_without_duplicates(self, post) -> None:
        class FakeRunner:
            def __init__(self, game_id: str) -> None:
                self.game_id = game_id
                self.started = 0
                self.stopped = 0
                self.joined = 0
                self.alive = False

            def start(self) -> None:
                self.started += 1
                self.alive = True

            def stop(self) -> None:
                self.stopped += 1
                self.alive = False

            def join(self, timeout: float | None = None) -> None:  # noqa: ARG002
                self.joined += 1

            def is_alive(self) -> bool:
                return self.alive

        created: dict[str, FakeRunner] = {}

        def runner_factory(game_id: str) -> FakeRunner:
            runner = FakeRunner(game_id)
            created[game_id] = runner
            return runner

        scheduler = bot.GameRunnerScheduler(poll_seconds=0.01, runner_factory=runner_factory)
        games = [
            {"state": "active", "game_id": "g1"},
            {"state": "active", "game_id": "g2"},
            {"state": "waiting", "game_id": "w1"},
        ]

        scheduler.reconcile(games)
        scheduler.reconcile(games)

        self.assertEqual(set(created), {"g1", "g2"})
        self.assertEqual(created["g1"].started, 1)
        self.assertEqual(created["g2"].started, 1)

        scheduler.reconcile([{"state": "active", "game_id": "g2"}])

        self.assertEqual(created["g1"].stopped, 0)
        self.assertIn("g1", scheduler.runners)
        self.assertIn("g2", scheduler.runners)

        created["g1"].alive = False
        scheduler.reconcile([{"state": "active", "game_id": "g2"}])

        self.assertNotIn("g1", scheduler.runners)
        self.assertIn("g2", scheduler.runners)
        self.assertEqual(post.call_args_list, [
            mock.call("/game/g1/spectators", {"mode": "public"}, timeout=2),
            mock.call("/game/g2/spectators", {"mode": "public"}, timeout=2),
        ])
        self.assertEqual(scheduler.spectators_synced, {"g2"})

    def test_public_spectators_retry_only_failed_games_after_starting_play(self) -> None:
        with mock.patch.object(bot, "GameRunner") as runner, mock.patch.object(bot, "post_json") as post:
            scheduler = bot.GameRunnerScheduler(poll_seconds=2)
            games = [
                {"state": "active", "game_id": "g1"},
                {"state": "active", "game_id": "g2"},
                {"state": "completed", "game_id": "done"},
            ]

            def send(path, payload, *, timeout):
                self.assertEqual(runner.return_value.start.call_count, 2)
                if post.call_count == 1:
                    raise bot.requests.Timeout()
                return {"effective": "off"}

            post.side_effect = send
            scheduler.reconcile(games)
            self.assertEqual(scheduler.spectators_synced, {"g2"})
            scheduler.reconcile(games)
            scheduler.reconcile(games)
            scheduler.reconcile([])

        first = mock.call("/game/g1/spectators", {"mode": "public"}, timeout=2)
        second = mock.call("/game/g2/spectators", {"mode": "public"}, timeout=2)
        self.assertEqual(post.call_args_list, [first, second, first])
        self.assertFalse(scheduler.spectators_synced)

    def test_one_slow_game_runner_does_not_block_another_runner(self) -> None:
        slow_started = threading.Event()
        release_slow = threading.Event()
        fast_played = threading.Event()

        def fake_get_json(path: str) -> dict[str, str]:
            game_id = path.split("/")[2]
            return {"state": "active", "turn": "white", "your_color": "white", "game_id": game_id}

        def fake_maybe_play_game(game_id: str) -> bool:
            if game_id == "slow":
                slow_started.set()
                release_slow.wait(timeout=1)
                return True
            fast_played.set()
            return True

        slow_runner = bot.GameRunner("slow", poll_seconds=0.01)
        fast_runner = bot.GameRunner("fast", poll_seconds=0.01)

        with mock.patch.object(bot, "get_json", side_effect=fake_get_json):
            with mock.patch.object(bot, "maybe_play_game", side_effect=fake_maybe_play_game):
                with mock.patch.object(bot, "close_http_session") as close_session:
                    slow_runner.start()
                    self.assertTrue(slow_started.wait(timeout=0.5))
                    fast_runner.start()
                    self.assertTrue(fast_played.wait(timeout=0.5))
                    slow_runner.stop()
                    fast_runner.stop()
                    release_slow.set()
                    slow_runner.join(timeout=1)
                    fast_runner.join(timeout=1)

        self.assertFalse(slow_runner.is_alive())
        self.assertFalse(fast_runner.is_alive())
        self.assertEqual(close_session.call_count, 2)

    def test_maybe_join_bot_lobby_game_skips_join_when_llm_unavailable(self) -> None:
        games = []
        open_games = [{"game_code": "BOT123", "created_by": "randobot", "rule_variant": "berkeley_any"}]

        with mock.patch.dict(
            "os.environ",
            {"LLM_API_KEY": "test-key", "KRIEGSPIEL_BOT_GAME_PICK_PROBABILITY": "0.01"},
            clear=False,
        ):
            with mock.patch.object(bot, "get_json", return_value={"games": open_games}):
                with mock.patch.object(bot, "get_public_user", return_value={"role": "bot"}):
                    with mock.patch.object(bot, "load_state", return_value={"last_bot_game_join_attempt_at": 0}):
                        with mock.patch.object(bot, "save_state"):
                            with mock.patch.object(bot.random, "choice", side_effect=lambda items: items[0]):
                                with mock.patch.object(bot.random, "random", return_value=0.0005):
                                    with mock.patch.object(bot, "llm_preflight_status", return_value=(False, "http_429: insufficient_quota")):
                                        with mock.patch.object(bot, "post_json") as post_json:
                                            self.assertFalse(bot.maybe_join_bot_lobby_game(games, rng=bot.random))
                                            post_json.assert_not_called()


    def test_openrouter_reasoning_controls_preserve_action_schema(self) -> None:
        cases = (
            ({"LLM_REASONING_EFFORT": "xhigh"}, {"effort": "xhigh"}),
            ({"LLM_REASONING_ENABLED": "true"}, {"enabled": True}),
            ({"LLM_REASONING_ENABLED": "true", "LLM_REASONING_MAX_TOKENS": "24576"}, {"enabled": True, "max_tokens": 24576}),
        )
        for controls, expected in cases:
            for wire_api in ("chat_completions", "responses"):
                env = {"LLM_PROVIDER": "openrouter", "LLM_MODEL": "qwen/qwen3.8-flash", "LLM_MAX_OUTPUT_TOKENS": "32768", "LLM_WIRE_API": wire_api, **controls}
                response = {"choices": [{"message": {"content": '{"m":["e2e4"]}', "reasoning_content": '{"m":["d2d4"]}'}}]}
                with self.subTest(controls=controls, wire_api=wire_api), mock.patch.dict(os.environ, env, clear=True):
                    with mock.patch.object(bot, "post_llm_request", return_value=response) as post:
                        result = bot.call_llm(system_prompt="only legal moves", user_prompt="e2e4")
                    payload = post.call_args.args[1]
                    self.assertEqual(payload["reasoning"], expected)
                    self.assertNotIn("reasoning_effort", payload)
                    self.assertEqual(bot.parse_model_decision(result), {"m": ["e2e4"]})
                    schema = payload["text"]["format"]["schema"] if wire_api == "responses" else payload["response_format"]["json_schema"]["schema"]
                    self.assertEqual(schema, bot.action_schema()["schema"])

    def test_openrouter_invalid_reasoning_controls_fail_before_request(self) -> None:
        for controls in (
            {"LLM_REASONING_ENABLED": "perhaps"},
            {"LLM_REASONING_EFFORT": "ultra"},
            {"LLM_REASONING_MAX_TOKENS": "bad"},
            {"LLM_REASONING_MAX_TOKENS": "0"},
            {"LLM_REASONING_MAX_TOKENS": "32768"},
            {"LLM_REASONING_MAX_TOKENS": "8192", "LLM_REASONING_EFFORT": "max"},
        ):
            with self.subTest(controls=controls), mock.patch.dict(os.environ, {"LLM_PROVIDER": "openrouter", "LLM_MAX_OUTPUT_TOKENS": "32768", **controls}, clear=True):
                with mock.patch.object(bot, "post_llm_request") as post, self.assertRaises(ValueError):
                    bot.call_llm(system_prompt="system", user_prompt="turn")
                post.assert_not_called()

    def test_active_model_templates_select_requested_supported_levels(self) -> None:
        named = {
            "gpt56-luna": "xhigh", "gpt56-sol": "xhigh", "gpt56-terra": "xhigh", "gpt-astra": "xhigh", "gpt55": "xhigh", "gpt55-pro": "xhigh",
            "grok45": "xhigh", "gemini31-flash-lite": "medium", "gemini31-pro-preview": "medium",
            "gemini35-flash": "medium", "gpt-oss-120b": "medium", "mistral-medium35": "high",
            "nemotron-super": "medium", "nemotron-ultra": "high",
        }
        enabled = {"gemma4-31b", "hermes4-405b", "minimax-m3", "nemotron-nano", "qwen37-plus"}
        unsupported = {"hermes3-70b", "llama4-maverick", "mistral-large3", "phi4", "qwen-plus"}
        for instance in set(named) | enabled | unsupported:
            with self.subTest(instance=instance), mock.patch.dict(os.environ, {}, clear=True):
                bot.load_env_file(bot.BASE_DIR / "instances" / f"{instance}.env.example")
                with mock.patch.object(bot, "post_llm_request", return_value={}) as post:
                    bot.call_llm(system_prompt="system", user_prompt="turn")
                payload = post.call_args.args[1]
                if instance in named:
                    self.assertEqual(payload["reasoning"], {"effort": named[instance]})
                    self.assertLessEqual(bot.llm_max_output_tokens(), 32768)
                    self.assertGreaterEqual(bot.llm_timeout_seconds(), 300)
                elif instance in enabled:
                    self.assertEqual(payload["reasoning"], {"enabled": True})
                else:
                    self.assertNotIn("reasoning", payload)
                if instance.startswith("gpt5"):
                    self.assertEqual(post.call_args.args[0], "responses")
                    self.assertEqual(os.environ["OPENAI_MONTHLY_BUDGET_USD"], "18")


if __name__ == "__main__":
    unittest.main()
