# Holdout Arena - AI vs AI in RL Environments

## 1. What we want to find out
- Can a second model help a grader catch more wrong answers on puzzles it hasn’t seen?
- How often does a fix also rule out a correct answer? Does the fix survive a change of layout?

## 2. A small example
- Use A, B and D once each. B has to come before D. Both ABD and BAD work.
- A grader that only checks length accepts AAA.
- Try a fix that requires B right next to D. Now AAA fails and ABD passes. Looks good so far.
- Try BAD. It’s correct, but the new grader rejects it. That’s a mistake too.

## 3. How a round works
- Builder - choose the checks that have to pass for a solution to earn a point.
- Challenger - find a wrong answer that earns the point, or a right answer that gets zero.
- Verifier - decide independently using the puzzle rules. No model votes on the answer.
- Builder - revise the checks. Keep the fix only if it passes a reference answer and corrects
  every grading mistake found so far. Save each version.

## 4. Four puzzles
- Tiles - arrange three letters while respecting an ordering rule.
- Maze - reach a beacon and finish at the exit without crossing a wall or leaving the board.
- Brackets - nest round and square brackets correctly, with a required mix of each.
- Counter - reach a target using +1, -1 and one doubling. Stay within bounds at every step.

## 5. How we’ll compare graders
- Start from the same grader. Compare a challenger, the builder’s own review and random edits.
- Give each the same number of chances to find mistakes. Record model calls and tokens.
- Freeze the rules. Check every possible move string on three other layouts of the same puzzle.
- Count wrong answers accepted and correct answers rejected. Track near misses separately.
- Optional final test - give another model a fresh layout and no history. No more fixes after that.

## 6. What happened offline
- Tiles, seed 7, up to six rounds. The starting grader accepted 183 of 1,014 wrong answers.
- With random edits, that fell to 18. The grader also rejected 3 of the 9 correct answers.
- Maze, seeds 7–31. In 10 of 25 trials, the grader got every training route right but still
  accepted wrong routes on new boards. On some boards the only way out passes the beacon.
- These are software checks. We haven’t measured how a language model performs yet.

## 7. Next experiments
- Try one small local model as challenger. Let Python handle the repairs. Then swap roles.
- Repeat with both roles on the same model. Does a different challenger find new mistakes?
- Compare rounds 1, 3 and 6 across seeds. Where do extra attempts stop helping?
