# Exploratory combat control

The original six policies remain the primary study. While inspecting training menus, subtracting the search offset from the joint network exposed a large shift toward ending turns. This extra experiment was added after that observation. It is outside the original plan and cannot provide a fresh confirmation on the original evaluation seeds.

Reuse the exact trained build block. Restart combat from the same self-trained parent with the same targets, scale, minibatches, optimizer, gradient cap and number of steps. Add 0.2 times KL(parent before search || new before search) inside the combat term. All actions get identical treatment. No term uses an action's name, type or identity. Check the unregularized rerun against every parameter of the original joint policy.

Evaluate on all original test starts and all held-out combat menus. Report the effect both before and after search, including probability of ending the turn, one-step gains and full starts. Keep the actor offline. Do not select the regularizer or penalty coefficient by test performance.
