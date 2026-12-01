# Scarletthorn gathering / 红针晶簇采集

Experimental one-time task: `src.task.gathering.route_task.ScarletthornTask`.
The same file defines `Task` as its MCP entry point.

The latest complete automatic collection run added three Scarletthorn to the
Bag, but the Python task ended `failed` because its receipt counter saw only
two. Collection is evidenced by the inventory increase; final acceptance is
still incomplete while receipt counting is being repaired.

## Starting a tracked batch

Use the Chinese game UI and a living melee character. In the Bag's Materials
category, select 红针晶簇, then 富集区采集获得. The game selects a resource area;
the task recognizes its map marker and verifies the title 红针晶簇富集区域 before
using 前往. It handles the nearby-beacon confirmation when present.

This initial implementation is limited to the recorded 荒石高地 coastal map at
the recorded map zoom. It verifies a terrain anchor before movement. A tracked
area outside this map or too far from its arrival beacon is rejected. It gathers
one visible batch and reports only confirmed Scarletthorn loot receipts. It does
not claim to exhaust a region or automatically traverse all resource areas.

The separate `Western camp route` option selects the recorded west-camp
route: the western 远望营地 small beacon, the adjacent pair, then the third deposit.
It is disabled by default. A missing tracked marker stops the default mode;
it never silently changes routes.
The beacon's region and type are checked before travel. This route still needs
a fresh uninterrupted end-to-end validation; its earlier navigation attempt
stopped on a tree rather than retrying indefinitely.

For the recorded enrichment center near reference `(1208,966)`, the task uses
the eastern three-deposit position near `(1224,950)` after reaching the area.
Public Collect501 nodes `122004095`, `122004096`, and `122004097` place the
crystals around world `(-386,-288,210)`, about 12m from the center and 3m lower.
Their static coordinates were checked against the
[public map node dataset](https://cdn.th.gl/wuthering-waves/nodes/AkiWorld_WP.377a441b2d8ccd6ab9b56c3ee0c0107e.raw).
Visible crystal detection is still required before attacking these positions.

## Capture and controls

The validated device is official cloud Wuthering Waves in Edge, using OK-script's
WebRTC capture at 1280×720. The browser may remain minimized. Before each action
group, the task requires advancing timestamps from the same live video source
and restores the video element's keyboard focus without activating the desktop
window. A nonempty cached screenshot alone does not count as a healthy stream.

Navigation uses short movement pulses, opening the map after each pulse for a
new player-position observation. A short W pulse exposes the camera's forward
direction through the visible player arrow. It avoids middle-click camera reset,
which can lock enemies. A position jump, lost anchor, two stalled observations,
or the 40-pulse limit stops the attempt and releases held inputs.

For airborne approaches, Space exits soaring, followed by raw left-button input
to descend. After the T icon returns, two map positions are read one second
apart and must drift no more than 2px in XY. This rejects lingering automatic
forward movement; it is not a strict check that the character has landed in Z.

Live input checks showed pointer recentering in the map, while a 40px horizontal
move in the world changed heading by about 6 degrees. `align_flight_heading`
uses bounded horizontal steps of at most 100px and does not use middle-click.

Mining requires visible pink crystal candidates against the recorded rock
background. Failure to see a candidate means uncertain visibility, not proof
that the area is depleted. Attacks are bounded; missing loot never counts as
success. Persistent toast text is counted once per attack window, and a new
window requires the old toast to clear. After a positive receipt, attacks pause
until two clear observations separate the next batch. Late receipts are still
observed during the pause. Non-overlapping receipts within a single attack
batch can still be undercounted conservatively.

`mining_attack` uses `interaction.mouse_down/up`, including a 1.4s heavy-attack
hold, with release in `finally`. It does not use `BaseWWTask.click`, which
shortens left-button holds.

## Validation and remaining checks

- Three real Scarletthorn receipts were observed during segmented live mining:
  two adjacent deposits followed by one third deposit. These were not one
  uninterrupted run of the final task.
- Minimized capture was validated with advancing WebRTC timestamps and two
  map-open/map-close round trips.
- Real full-frame fixtures cover map anchors, rotated player arrows, tracked
  marker states, visible crystals, collected scenes, and loot text.
- The GUI task card is registered. Its Start-button lifecycle has not yet been
  exercised; live testing uses the project's OK-script MCP runtime.
- The live tracked-area run reached the enrichment center automatically, then
  stopped because no crystal was visually confirmed. A repeat approach stopped
  at a rock/tree obstacle. Neither attempt established uninterrupted collection.
- Later debugging at the new western deposit showed `红针晶簇×1` in run
  `98dcadc05af54ddcb754cbf92dd3f63c`. The toast persisted across two frames and
  counted as one receipt. The Bag in run `a33f8be976834f25b0b8ae10c3658c14`
  showed 8 Scarletthorn, up from the previously observed 6, confirming two new
  items during this debugging segment. Character 2 fell under enemy attacks and
  the game switched to character 1. These observations do not attribute every
  drop to a single input fix.
- The latest complete offline regression run passed 96 tests. This does not
  establish obstacle avoidance or final one-click mining success.
- Run `390d521afe51403c971ff4b1e3c8d56c` failed at takeoff because the flight
  tool was not selected.
- Run `76a49a2dcf3a4457b9eb4e92ef9a4d44` failed because the old tracked cart template scored `0.843677`,
  below `0.85`. A core-marker template was added and matched at about `0.910`;
  the acceptance threshold remains `0.85`.
- Run `177be454c5614917a725fe2a1df2ff0a` completed automatic teleport, the new
  mouse-based heading alignment, soaring, Space plus raw-left-button descent,
  the XY-stability check, ground approach, and collection at the eastern three
  deposits. The Bag increased from 8 in `a33f8be976834f25b0b8ae10c3658c14` to
  11 in `f635140e0cbe43b1b9db666375ae330b`, evidencing three newly collected
  Scarletthorn through this complete automatic flow. The Python task still
  ended `failed`: the peak simultaneous receipt count was 2 against an expected
  3. The attack-batch window fix now has offline coverage for separated 2+1
  receipts and persistent toasts; a fresh three-deposit repeat has not passed
  acceptance after that fix.
- A subsequent production-controls validation at the southern public-map
  pair (`ff43277887fe4d3ba3a981d398c3fb3a`) reached the target within 3 map
  pixels but rejected the world view because Scarletthorn was not visually
  confirmed. It issued no mining attacks there. Static resource coordinates
  are not sufficient evidence of the live mineral type or visibility.

Attempt artifacts are written to the MCP run directory, or a new
`logs/gathering/<attempt>` directory for GUI execution. `result.json` is written
only after the required loot has been confirmed.

Local full screenshots include account overlays. Review and redact personal
information before publishing these fixtures or original template sources.
Two public full-frame fixtures have account-watermark redaction outside feature ROIs; unmodified originals are retained in ignored `logs/private-template-originals/`.

The game's mining-resource tracking was added in the
[official 2.6 release notes](https://www.taptap.cn/moment/709842830398328281).
The initial fixed route was cross-checked against
[GamerSky's Scarletthorn collection guide](https://www.gamersky.com/handbook/202406/1763052.shtml).
