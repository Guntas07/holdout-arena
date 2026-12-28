import unittest

from holdout.courier import EXIT, STOP, Board, State, approve, generate, reference, routes
from holdout.interventions import INF, best
from holdout.learning import Dynamics, Learner, learn


class TestLearner(unittest.TestCase):
    def test_backward_viability_matches_exhaustive_solutions(self):
        for seed in (409, 410, 411):
            board = generate(seed)
            for layout in (board, board.change(board.editable[:2])):
                for grader in range(16):
                    actual = Dynamics(layout, grader, True)
                    self.assertEqual(actual.viable(State()), best(routes(layout), grader) < INF)

    def test_shield_excludes_all_bad_prefixes(self):
        board = generate(829)
        env = Dynamics(board, 15, True)
        visited = set()

        def explore(state, cells):
            if state in visited:
                return
            visited.add(state)
            for letter, next_state, reward, done in env.options(state):
                self.assertNotEqual(letter, STOP)
                path = cells + (next_state.cell,)
                self.assertTrue(approve(3, reference(board, path)))
                if done:
                    self.assertEqual(next_state.cell, EXIT)
                    self.assertGreater(reward, 0)
                    self.assertTrue(approve(15, reference(board, path)))
                else:
                    explore(next_state, path)
        explore(State(), (0,))

    def test_infeasible_board_does_not_force_movement(self):
        board = Board(3, 6, 7, 8, 9, (1, 4))
        learner = Learner(Dynamics(board, 15, True), 1)
        self.assertEqual(learner.episode(True), ("X", (0,), 0))

    def test_checkpoint_evaluation_does_not_perturb_training(self):
        board = generate(430)
        last = list(learn(board, 6, False, 123, (5, 20, 250)))[-1]
        self.assertEqual(last, next(learn(board, 6, False, 123, (250,))))
        self.assertEqual(sum(last[1]["prefix_counts"].values()), 250)
