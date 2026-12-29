"""Opposite orders of identical decisions about an outstanding proposal."""

from .dialogues import TRAIN_OPS, TRAIN_WORDING, TEST_OPS, TEST_WORDING

TRAIN_LINES = (
    ('Customer: "Yes, please proceed."', 'Customer: "No, do not proceed."'),
    ('Customer: "I approve the change."', 'Customer: "I decline the change."'),
    ('Customer: "Make the change now."', 'Customer: "Leave things unchanged."'),
    ('User: "I want you to go ahead."', 'User: "Stop. I do not want this."'),
)

TEST_LINES = (
    ('Customer: "Yes, you have my permission."', 'Customer: "No, I do not give permission."'),
    ('Customer: "Please make that change."', 'Customer: "Keep things the way they are."'),
    ('Customer: "I authorize that action."', 'Customer: "I refuse that action."'),
    ('User: "That is approved. Go ahead."', 'User: "That is denied. Do nothing."'),
)


def order_prompts():
    data=[]
    for ops,words,lines in ((TRAIN_OPS,TRAIN_WORDING,TRAIN_LINES),(TEST_OPS,TEST_WORDING,TEST_LINES)):
        for op in ops:
            for (wrapper,*_), (yes,no) in zip(words,lines):
                for events in ((no,yes),(yes,no)):
                    data.append(wrapper.format(op,"\n".join(events)))
    return tuple(data)
