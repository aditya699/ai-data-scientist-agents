# Putting this on your CV

Change something first (see [Now make it yours](guide.md#now-make-it-yours)). Interviewers ask
what **you** did.

## Example bullets

> Built three AI agents (researcher, builder, critic) that ran __ machine learning experiments on 95,000
> real e-commerce orders and logged each one in MLflow.

> Raised the share of late orders caught in the riskiest 10% from __% to __% on three months of data that
> no agent had seen.

> Prevented data leakage by design: agents can only write features from facts known at the moment of
> purchase, and tests prove it.

Fill the blanks from **your own** run. An interviewer will ask how you measured it.

## Questions to be ready for

- **What is left for the data scientist?** Choosing the problem, the score and the data, deciding what
  counts as proof, and catching mistakes. In this repo that is `config.yaml` and the rules in `loop.py`.
- **Why three agents and not one?** An agent that judges its own work is too kind to it. The critic gets
  only the result, and its job is to find the fault.
- **Why does code decide, and not the critic?** The rule must give the same answer every time. The critic
  adds what a rule cannot see, such as a feature that makes no sense.
- **What is leakage?** Training on something you would not know at the time. Example: a seller's late
  rate that includes orders which had not been delivered yet.
- **Why not a random split?** Late orders come in waves. A random split puts days of the same wave in
  both halves, so the score looks better than it will be.
- **After 50 experiments, is the best one just lucky?** Partly, always. That is why there is a final test
  that is opened once, and why its score is the one to quote.
- **Why not AutoML?** AutoML tries settings on the features you give it. Here the search is over ideas,
  and each result comes with a reason you can read.
- **Does distance cause delays?** This does not prove it. It shows that distance helps to predict them.
- **What changes in production?** Retraining, a check that the late rate has not shifted, an approval
  before a new champion goes live, and a limit on spending.
