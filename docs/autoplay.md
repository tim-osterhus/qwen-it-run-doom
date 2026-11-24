# Letting Bonsai play the guest

The controller can sit outside the game circuit once live input works. Use the image from the last accepted frame and the actions supported by the current build. Ask Bonsai for one label, validate it, encode it as a normal short-tic command, and submit it with the accepted-state identifier. Wait for the successor before asking for another choice.

## First experiment

Use a separate upstream Ternary Bonsai 2 4B vision session with its matching Q8_0 `mmproj`. Upscale the 80×50 framebuffer by nearest neighbor for the observation. Supply a goal, the allowed actions, and a short history of chosen moves. Limit output to one of the allowed labels with a decoding grammar where supported and validate the exact output at the host boundary. The action table carries four-byte command packets. Controller replies never directly modify world state.

For example, a system prompt can say:

> Play from the latest frame. Your goal is to move through the room. Choose exactly one listed action. Output its label alone.

Use the same controller interface for manual input or automated decisions. The state identifier binds each move to the frame the controller saw. A response to an old frame must be rejected. Invalid output leaves the previous frame available and the controller can try again.

## Same model family and same modified checkpoint

The upstream checkpoint is multimodal. Running the vision policy with the exact modified gameplay GGUF requires a separate test of its image path, tokenizer, projector compatibility, and language behavior. Treat gameplay and policy as separate inference contexts so visual tokens and policy generation cannot overwrite the game's carried state. On an 8 GiB GTX 1080, concurrent residency may require too much VRAM. Sequential policy/game inference or a policy session on a separate machine can test the loop first. [Upstream vision instructions](https://huggingface.co/prism-ml/Ternary-Bonsai-2-4B-gguf#image--text)

The first acceptance test is a two-turn run with a scripted policy, then a short run with Bonsai choosing from genuine successive images. Log the accepted image, action, and resulting state ID each time. Rate feasibility separately from how well the model navigates. The controller's added latency and any needed GPU memory are still unmeasured.
