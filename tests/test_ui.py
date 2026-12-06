"""Vérifications du parcours utilisateur dans Streamlit."""
import unittest
from concurrent.futures import Future
from pathlib import Path
from unittest.mock import Mock, patch

from streamlit.testing.v1 import AppTest

from recommender.engine import Recommender, UserProfile
from evaluation.personas import DEMO_PERSONAS
from recommender.shared import DEFAULT_MODEL

APP = Path(__file__).resolve().parents[1] / "app.py"
EXAMPLE = "Je souhaite faire un sport régulier pour améliorer mon endurance et me détendre."


class QuestionnaireAndChatTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Recommender()

    def setUp(self):
        self.enterContext(patch.dict("os.environ", {"LLM_PROVIDER": "off"}))
        self.sbert = Future()
        tfidf = Future()
        tfidf.set_result((self.engine, None, 0.0))
        self.enterContext(patch("recommender.shared.start_engine", side_effect=lambda key=DEFAULT_MODEL: self.sbert if key == DEFAULT_MODEL else tfidf))
        self.get_engine = self.enterContext(patch("recommender.shared.get_engine", return_value=tfidf.result()))
        self.logged = self.enterContext(patch("recommender.telemetry.log_run"))
        self.app = AppTest.from_file(str(APP), default_timeout=15).run()
        self.assertFalse(self.app.exception)

    def submit(self):
        next(button for button in self.app.button if button.label == "Trouver mes sports").click().run()
        self.assertFalse(self.app.exception)

    def submit_example(self):
        self.app.text_area(key="txt").set_value(EXAMPLE)
        self.submit()

    def test_random_example_fills_and_submits_the_verified_profile(self):
        self.app.button(key="random_profile").click().run()
        first = self.app.session_state["demo_label"]
        self.app.button(key="random_profile").click().run()
        second = self.app.session_state["demo_label"]
        self.assertNotEqual(first, second)
        example = next(persona for persona in DEMO_PERSONAS if persona.demo_label == second)

        self.submit()
        self.assertEqual(self.app.session_state["base_profile"], example.profile)
        results = self.engine.recommend(example.profile)["results"]
        self.assertEqual(len(results), 5)
        self.assertEqual([card.value for card in self.app.subheader], [result.name for result in results])

    def test_reset_clears_the_history_and_restores_the_questionnaire(self):
        self.app.text_area(key="txt").set_value(
            "J’aime pratiquer avec des amis et je veux améliorer mon endurance."
        )
        self.submit()
        base = self.app.session_state["base_profile"]
        first_ranking = [card.value for card in self.app.subheader]

        self.app.chat_input[0].set_value("Je ne veux aucun sport aquatique.").run()
        self.assertFalse(self.app.exception)
        updated = self.app.session_state["profile"]
        self.assertTrue(updated.no_water or "sports_aquatiques" in updated.excluded_groups)
        self.assertTrue(self.app.session_state["chat"])

        self.app.button(key="reset_chat").click().run()
        self.assertFalse(self.app.exception)
        self.assertEqual(self.app.session_state["profile"], base)
        self.assertEqual(self.app.session_state["chat"], [])
        self.assertEqual([card.value for card in self.app.subheader], first_ranking)

    def test_quick_filters_find_new_sports_and_survive_chat_reset(self):
        self.submit_example()
        _, original, _ = self.logged.call_args.args
        initial_sports = [result.name for result in original["results"]]
        self.app.selectbox(key="quick_environment").select("intérieur").run()
        self.app.checkbox(key="quick_solo").check().run()
        self.app.selectbox(key="quick_budget").select(10).run()
        self.assertFalse(self.app.exception)
        _, filtered, _ = self.logged.call_args.args
        expected = {
            item["name"] for item in original["anatomy"]
            if item["retained"] and "intérieur" in item["row"].environnement_l
            and item["row"].solo_possible and item["row"].budget_seance_min_eur <= 10
        }
        self.assertEqual({item["name"] for item in filtered["anatomy"] if item["retained"]}, expected)
        filtered_sports = [sport.value for sport in self.app.subheader]
        self.assertTrue(set(filtered_sports) - set(initial_sports))

        self.app.chat_input[0].set_value("Je ne veux aucun sport aquatique.").run()
        updated, _, _ = self.logged.call_args.args
        self.assertEqual((updated.quick_environment, updated.quick_solo, updated.quick_budget), ("intérieur", True, 10))
        self.app.button(key="reset_chat").click().run()
        self.assertEqual([sport.value for sport in self.app.subheader], filtered_sports)
        self.app.button(key="clear_filters").click().run()
        self.assertFalse(self.app.exception)
        self.assertEqual([sport.value for sport in self.app.subheader], initial_sports)

    def test_quick_filters_respect_constraints_from_the_text(self):
        budget_text = "Mon budget est de 5 euros par séance maximum. Je veux améliorer mon endurance."
        for added_cap, effective_cap in [(10, 5), (0, 0)]:
            result = self.engine.recommend(UserProfile(text=budget_text, quick_budget=added_cap))
            self.assertEqual(result["resolved"].p.budget_seance_max, effective_cap)
            self.assertTrue(all(sport.row.budget_seance_min_eur <= effective_cap for sport in result["results"]))
        place = UserProfile(text="Je ne veux pas pratiquer en intérieur. Je veux développer mon endurance.",
                            quick_environment="intérieur")
        self.assertEqual(self.engine.recommend(place)["n_kept"], 0)

    def test_comparison_uses_two_distinct_recommendations(self):
        with patch.object(self.engine, "recommend", wraps=self.engine.recommend) as recommend:
            self.submit_example()
            self.app.radio[0].set_value("Comparer deux sports").run()
            second = self.app.selectbox(key="compare_second").value
            self.app.selectbox(key="compare_first").select(second).run()
            self.assertEqual(recommend.call_count, 1)
        self.assertFalse(self.app.exception)
        table = self.app.table[0].value
        self.assertEqual(len(set(table.columns)), 2)
        self.assertEqual(table.columns[0], second)
        self.assertIn("Budget par séance", table.index)
        self.assertIn("Objectifs travaillés", table.index)

    def test_first_results_are_available_while_sbert_loads(self):
        self.get_engine.assert_not_called()
        self.submit_example()
        self.assertEqual(len(self.app.subheader), 5)
        self.get_engine.assert_called_with("tfidf")
        self.app.button(key="enable_sbert").click().run()
        self.get_engine.assert_called_with("tfidf")

        semantic = Mock(wraps=self.engine)
        semantic.embedder = object()
        self.sbert.set_result((semantic, None, 0.0))
        self.app.run()
        self.get_engine.assert_called_with("tfidf")
        self.get_engine.return_value = self.sbert.result()
        self.app.button(key="enable_sbert").click().run()
        self.assertFalse(self.app.exception)
        self.get_engine.assert_called_with(DEFAULT_MODEL)
        self.assertEqual(self.logged.call_args.args[2], DEFAULT_MODEL)
