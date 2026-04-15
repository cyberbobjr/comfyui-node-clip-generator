"""
Gemma4PromptGen - ComfyUI Node (v1.0)
=======================================
Multi-model prompt engineer powered by local Gemma 4 via llama-server.

  IMAGE MODELS (single image output):
    • Flux.1  — natural language, subject-first, cinematographic
    • SDXL    — booru-style comma-separated tags, quality headers, neg prompt
    • Pony XL — booru tags with score/rating prefix, e621 style
    • SD 1.5  — classic SD weighted natural language

  VIDEO MODELS (temporal / motion output):
    • LTX 2.3 — cinematic arc: BEGINNING/MIDDLE/END, audio layer, LTX-native
    • Wan 2.2  — motion-first, camera language, 80-120w, optional I2V grounding

Modes:
  PREVIEW  — Flushes VRAM, calls llama-server, stores prompt, halts pipeline.
  SEND     — Outputs stored prompt, kills llama-server process, frees VRAM.

Backend: llama-server (llama.cpp) running Gemma 4 31B abliterated GGUF locally.
llama-server must be running before PREVIEW is triggered.

All models support: NSFW content, image grounding (I2V/I2I), character lock,
environment presets, dialogue injection, seed-controlled randomness.

Part of the LoRa-Daddy toolkit.
"""

import os
import random
import re
import threading
import time

from . import llama_backend
from . import prompts as _prompts

# System prompts live in prompts.py (one source of truth for every Gemma4 node).
# These local aliases keep the rest of this file readable.
SYSTEM_LTX = _prompts.SCENE_LTX
SYSTEM_LTX_SCREENPLAY = _prompts.SCENE_LTX_SCREENPLAY
SYSTEM_WAN = _prompts.SCENE_WAN
SYSTEM_FLUX = _prompts.SCENE_FLUX
SYSTEM_SDXL = _prompts.SCENE_SDXL
SYSTEM_PONY = _prompts.SCENE_PONY
SYSTEM_SD15 = _prompts.SCENE_SD15


# ══════════════════════════════════════════════════════════════════════════
#  ENVIRONMENT PRESETS
#  Each value: (location, lighting, sound)
#  None = LLM decides.  "RANDOM" = seed-picked at runtime.
# ══════════════════════════════════════════════════════════════════════════
ENVIRONMENT_PRESETS = {
    "None — LLM decides": None,
    "🎲 Random — seed picks": "RANDOM",

    # ── NATURAL ──────────────────────────────────────────────────────────
    "🏖 Beach — golden hour": (
        "wide open beach at golden hour, warm amber light raking low across wet sand, "
        "shallow surf foaming in irregular sheets over the flat shore, "
        "distant horizon blurred with sea haze, seaweed and shell fragments at the tide line, "
        "salt crust on every exposed surface, damp sand firm underfoot then soft further up the beach",
        "warm directional sidelight from the low sun, long soft shadows stretching inland, "
        "orange-gold palette with deep blue shadows pooling in the wet sand troughs",
        "rolling waves building and collapsing, wind-carried spray hissing across the sand, "
        "distant gulls, the hollow clap of a wave folding on itself"),

    "🏔 Mountain peak — dawn": (
        "exposed mountain summit at first light, vast sky opening below in every direction, "
        "cold thin air, bare grey-brown rock underfoot fractured into angular plates, "
        "pale blue and rose light spreading from the east across cloud layers far below, "
        "distant ranges stretching to a gently curved horizon, breath visible in the cold",
        "cold directional dawn light from the east, high contrast, no fill light, "
        "long purple shadows from every ridge and rock formation, rose-to-blue sky gradient",
        "wind building and fading in slow gusts, deep silence between them, "
        "the creak of cold rock contracting, faint echo from the valley below"),

    "🌲 Dense forest — diffused green": (
        "deep forest interior, canopy dense and fully closed 20 metres overhead, "
        "light filtering down in soft broken columns through layered leaves, "
        "moss-covered ground, ferns at knee height filling every gap between roots, "
        "standing water in root depressions reflecting green light back upward, "
        "bark textured with lichen and fungal rings, the space between trunks creating receding depth",
        "diffused green-filtered light with no hard shadows, uniform soft fill from the canopy above, "
        "every surface tinted with reflected chlorophyll green",
        "birdsong in overlapping species layers, wind audible in the canopy but absent at ground level, "
        "a dry leaf shifting somewhere unseen, distant running water"),

    "🌊 Underwater — shallow reef": (
        "shallow tropical reef underwater, clear turquoise water with 20-metre visibility, "
        "shafts of broken sunlight refracting through the rippling surface in caustic patterns, "
        "staghorn and brain coral formations in soft focus below, "
        "small fish holding station in the gentle current, everything moving in slow surge rhythm",
        "caustic light patterns dancing across every surface from above, "
        "high-key teal-blue overall, darker blue fading into depth below",
        "muffled pressure, the steady rise of bubbles, distant boat hull drone, "
        "the creak of coral in the current"),

    "🌧 Rain-soaked city street — night": (
        "rain-soaked urban street at night, wet asphalt reflecting neon signs "
        "in elongated distorted colour streaks, steam rising from iron grates in the road, "
        "pools of amber streetlight surrounded by dark, blurred traffic in background, "
        "awnings dripping, gutters running",
        "neon colour reflections in puddles — red, blue, white, amber — "
        "cool blue ambient fill, warm sodium overhead streetlamps",
        "rain on pavement in constant hiss, distant traffic, "
        "wet tyre sound on asphalt, footsteps echoing under an awning"),

    "🏜 Desert — midday heat": (
        "open desert at midday, bleached pale sand extending to a dead-flat horizon, "
        "air rippling with heat shimmer low above the ground, "
        "sky a brilliant white-blue with no cloud, no shade, no landmarks, "
        "surface cracked into geometric plates closer to the foreground",
        "brutal overhead sun, harsh vertical top-light with zero shadow relief, "
        "bleached palette — near-white sand, white-blue sky, black under anything that casts shade",
        "silence — then wind — then silence again, fine sand skittering across the crust"),

    "🌌 Night sky — open field": (
        "open field under a fully clear night sky, grass running to a dark horizon, "
        "the Milky Way arcing overhead in a dense band of blue-white stars, "
        "no artificial light source, ground-level detail barely visible in deep blue-black ambient",
        "starlight only, near-black ambient, faint blue-grey top-light from the sky itself, "
        "the Milky Way core casting a measurable soft gradient",
        "crickets in continuous layers, light wind through the grass, "
        "a frog somewhere, the profound silence beneath everything"),

    "🌁 Rooftop — city at night": (
        "high rooftop at night, city skyline spreading in every direction below, "
        "warm glow rising from the streets like a second horizon, "
        "wind at this height, ventilation stacks and water tanks breaking the flat roof surface, "
        "a parapet at the edge with the drop visible beyond it",
        "city glow from below as warm amber fill, cool blue sky above, "
        "backlit silhouette potential against the lit skyline",
        "distant city hum rising and falling, wind, "
        "an occasional siren rising from far below and fading"),

    "✈ Plane cockpit — cruising altitude": (
        "aircraft cockpit at cruising altitude, instrument panel spread in amber and green glow, "
        "black sky through the windshield, stars visible above the cloud layer, "
        "the vibration and low hum of engines constant beneath everything, "
        "oxygen mask clips and circuit breakers detailed on the overhead panel",
        "instrument panel glow from below — warm amber dials, green digital readouts — "
        "cool black from the windshield, no natural light",
        "engine hum constant and enveloping, radio static between calls, "
        "pressurised air hiss from the vents, the occasional click of switches"),

    # ── INTERIOR ─────────────────────────────────────────────────────────
    "🏠 Bedroom — warm evening": (
        "warm bedroom interior in the evening, a single bedside lamp casting a pool of amber light, "
        "soft shadow in the far corners, bed linen slightly rumpled with the weight of use, "
        "curtains drawn against the dark outside, a glass of water on the nightstand",
        "warm tungsten point source from the bedside lamp, soft falloff, "
        "intimate amber glow, deep shadow beyond its reach",
        "rain against the window glass if it's raining, or the distant low hum of the city through double glazing, "
        "the bed shifting under weight, fabric sliding on fabric, "
        "a phone on the nightstand screen briefly lighting then going dark, "
        "breathing — the rhythm and depth of it — the only sound that belongs to the room itself"),

    "🛁 Bathroom — steam and tile": (
        "steam-filled bathroom, a hot shower running behind frosted glass, "
        "white tile walls beaded with condensation, mirror completely fogged over, "
        "damp warm air thick enough to see, a folded towel on the rail, "
        "soap residue on the tile floor",
        "diffused warm light through frosted glass — soft, hazy, no hard edges, "
        "the steam itself lit from within",
        "shower hiss steady behind glass, water hitting tile, "
        "a slow drip from the tap, muffled echo in the tiled space"),

    "🪟 Penthouse — floor-to-ceiling glass": (
        "high-floor penthouse interior with floor-to-ceiling glass on two walls, "
        "city spread far below, clean minimal interior — low furniture in dark leather and pale stone, "
        "daylight flooding in from the glass wall, the room reflected in the glass at certain angles",
        "natural daylight through glass — even, cool, diffused by height and haze — "
        "city providing a continuous ambient glow from below at night",
        "near-silence — the city thirty floors below reduced to a formless low frequency hum, "
        "the building's HVAC cycling barely audible, glass creaking faintly in wind at this height, "
        "ice settling in a glass, the sound of someone's breathing amplified by the quiet, "
        "and the occasional deep resonant vibration of the building itself moving"),

    "🎹 Jazz club — late night": (
        "intimate jazz club late at night, low ceiling with exposed brickwork, "
        "small stage lit warm at the far end, tables pressed close together, "
        "a candle stub on each table burning low, smoke visible in the stage light, "
        "a bar along one wall with backlit bottles",
        "warm tungsten stage wash, candle fill table by table, "
        "deep shadow in the corners and upper walls",
        "a jazz trio — upright bass, brushed snare, and a tenor saxophone — playing a slow blues "
        "at the far end of the room, the saxophone filling the space and bending at the end of each phrase, "
        "the bassist walking the changes in a low steady pulse, brushes on the snare barely louder than breathing, "
        "a glass set down on the bar between phrases, low conversation that stops "
        "when the sax player leans into a long held note, "
        "the specific intimate acoustic of a low ceiling that puts the music right inside the chest"),

    "🚂 Train — moving through night": (
        "train carriage moving at night, window showing dark landscape "
        "with scattered lights passing in rhythm, warm interior against the cold black outside, "
        "moving reflections of the carriage interior in the glass, "
        "seats in worn fabric, the rhythmic sway of the carriage",
        "warm interior tungsten against total black window exterior, "
        "moving reflections layered over the dark passing world",
        "rhythmic track click accelerating and decelerating on curves, "
        "engine vibration through the floor, the world passing outside muffled by glass"),

    "💊 Underground club — strobes and bass": (
        "underground club at full capacity, strobes cutting the dark in sharp white intervals, "
        "bass pressure felt in the chest before it is heard, crowd pressed together in the dark, "
        "a DJ booth visible through smoke at the far end, coloured wash lights sweeping low",
        "stroboscopic white cuts, colour wash through smoke — purple, red, blue — "
        "near-black between flashes, faces caught in freeze-frame light",
        "bass at physical volume, the crowd as a breathing mass of sound, "
        "the specific compression of a room built for this volume"),

    "🏢 Office — after hours": (
        "corporate office after hours, desks empty and personal items abandoned mid-day, "
        "flat cold overhead fluorescent across an open-plan floor, "
        "city visible through floor-to-ceiling glass on one wall, "
        "the quality of silence that fills a building after everyone has left",
        "flat cold fluorescent overhead, warm city glow through the glass, "
        "clinical blue-white palette, long shadows from desk furniture",
        "air conditioning hum at low frequency, a distant elevator, "
        "the silence of an empty building with one person in it"),

    "🚗 Car — moving at night": (
        "car interior at night, moving through a lit city, streetlights sweeping "
        "through the windows in rhythmic pulses of amber and shadow, "
        "dashboard instruments glowing warm from below, city blurred and wet outside, "
        "the close interior smell of upholstery and warm electronics",
        "rhythmic streetlight sweeps through the windows, "
        "warm dashboard glow from below, moving pattern of light and shadow across interior surfaces",
        "engine, tyres on wet road, city muffled by glass, "
        "faint radio under everything"),

    # ── ICONIC LOCATIONS ─────────────────────────────────────────────────
    "🏰 Big Ben — Westminster at night": (
        "standing directly beneath the Elizabeth Tower on the Westminster Bridge approach, "
        "the illuminated clock face filling the upper frame, warm floodlit limestone glowing gold "
        "against a deep navy sky, the Thames visible beyond the stone parapet, "
        "black iron lampposts lining the bridge behind, black cabs and buses passing in soft blur",
        "warm sodium floodlighting on the tower face, cold blue ambient sky, "
        "wet stone reflecting gold below, the clock face its own light source",
        "distant Big Ben chime on the quarter, Thames wind across the bridge, "
        "traffic crossing behind, footsteps on stone"),

    "🗽 Times Square — peak night": (
        "standing at the centre of Times Square at 2am, surrounded by skyscrapers "
        "sheathed in animated LED billboards — saturated reds, whites, yellows cascading down the canyon walls, "
        "NASDAQ ticker scrolling, yellow cabs streaming through the intersection, "
        "tourists in every direction, steam rising from road grates",
        "total ambient saturation — no single source, light arriving simultaneously from every direction, "
        "colour-shifting as the billboards cycle",
        "traffic, crowd hum, distant busker, NYPD siren one block over, "
        "the specific sound of a city that never quietens"),

    "🗼 Eiffel Tower — sparkling midnight": (
        "standing on the Champ de Mars facing the Eiffel Tower at midnight, "
        "the hourly light show in full effect — 20,000 gold bulbs sparkling in random sequence "
        "across the iron lattice, the Seine to the left catching the glow, "
        "Parisian apartment blocks framing both sides, a few couples on the lawn nearby",
        "gold sparkle wash from the tower varying every second, "
        "deep blue ambient sky, distant street lamp orange at the park edges",
        "city ambience, wind across the park, the faint metallic creak of the iron structure, "
        "distant traffic on the quai"),

    "🌉 Golden Gate Bridge — fog morning": (
        "standing mid-span on the Golden Gate Bridge walkway, "
        "thick morning fog rolling in from the Pacific and swallowing the south tower completely, "
        "only the top third of the north tower visible above the fog line, "
        "the bridge roadway disappearing into white in both directions, "
        "the bay invisible below, cold salt air, the bridge's suspension cables vanishing into cloud",
        "flat diffuse fog light — directionless, grey-white, no shadows, "
        "every surface equally softened, the towers fading to silhouette then to nothing",
        "wind through the cables producing a low resonant hum that changes pitch with gusts, "
        "foghorn in the bay, distant muffled traffic"),

    "🏯 Japanese shrine — early morning": (
        "ancient Shinto shrine at first light, stone torii gate at the entrance "
        "casting a long shadow down the gravel path, stone lanterns lining both sides, "
        "cedar trees so tall the canopy closes overhead, "
        "moss on every stone surface, a single paper lantern still lit from overnight at the main hall",
        "cool blue pre-dawn light filtering through cedar, "
        "warm paper lantern glow at the gate, raking first light beginning on the gravel",
        "wind through cedar boughs, gravel shifting underfoot, "
        "distant temple bell, water dripping from a stone basin"),

    "🌆 Tokyo Shibuya crossing — night": (
        "the Shibuya scramble crossing at night between signal changes, "
        "hundreds of people streaming in every direction simultaneously, "
        "Shibuya 109 building and its neon crown directly ahead, "
        "rain-slicked asphalt reflecting every sign and screen in doubled colour, "
        "7-Eleven and Starbucks glowing warm through steam",
        "neon and LED saturation from every angle — amber, white, red, blue — no hard shadows, "
        "everything doubled in the wet ground",
        "crossing signal tone, crowd footsteps, idling cars, "
        "distant J-pop from a store entrance, the specific density of Shibuya at night"),

    "🌊 Amalfi Coast — cliff road": (
        "narrow coastal road cut directly into the Amalfi cliff face, "
        "turquoise Mediterranean far below catching direct sun and breaking white on the rocks, "
        "no barrier on the seaward side of the road, "
        "lemon groves terraced into the hillside above, "
        "a white-painted village visible across the bay in the afternoon haze",
        "Mediterranean full sun — hard, directional, high contrast, "
        "deep shadows in the cliff cuts, warm gold on the road surface",
        "sea wind, waves far below, a distant scooter engine, "
        "cicadas in the lemon trees above"),

    "🏖 Maldives — overwater bungalow at dusk": (
        "wooden deck extending directly over the lagoon from an overwater bungalow, "
        "water below so clear the sand and coral are visible in turquoise and white, "
        "dusk turning the horizon to a band of orange fading through pink to violet, "
        "the Indian Ocean completely flat, other bungalows in a line behind, "
        "a rope ladder descending from the deck edge into the glowing water",
        "last light warm orange from the horizon, cool violet sky above, "
        "water reflecting both colours simultaneously",
        "water lapping at the stilts below the deck in slow irregular rhythm, "
        "a wind chime on the bungalow moving in the sea breeze, "
        "a distant boat engine somewhere out on the lagoon, "
        "the reef making its evening clicks and pops beneath the surface, "
        "a fruit bat passing overhead, and underneath all of it the oceanic silence of open water at dusk"),

    "🎪 Coachella — main stage sunset": (
        "main Coachella stage at golden hour, the Indio desert stretching to the horizon behind the crowd, "
        "mountains blue and distant in the haze, the stage framed by its giant LED screen "
        "showing warm amber graphics matching the sunset, "
        "tens of thousands on the flat desert floor, dust haze in the air, flags and totems swaying",
        "golden hour desert sun from the west, warm amber fill from the stage screens, "
        "everything amber-soaked and backlit",
        "festival crowd roar, bass from the PA crossing the desert, "
        "the dry desert wind, helicopter overhead"),

    "🌃 Seoul Han River bridge — night": (
        "walking the pedestrian lane of the Banpo Bridge at night, "
        "Seoul's skyline reflected in the Han River below in a long shimmering stripe, "
        "the Moonlight Rainbow Fountain arcing jets of lit water from the bridge rail, "
        "apartment towers in every direction, Namsan Tower with its crown visible on the hill",
        "bridge lighting warm white, fountain colour wash cycling, "
        "Seoul skyline ambient glow on the water surface",
        "water jets from the fountain, Han River wind, "
        "distant city, a passing tour boat"),

    "🏔 High-altitude snowfield": (
        "open snowfield at high altitude, no trees, no shelter, "
        "snow surface wind-sculpted into slow sastrugi waves, "
        "a single ridge of darker rock breaking the white in the far distance, "
        "sky a deep near-violet blue at this altitude, "
        "breath visible in long plumes, footstep tracks the only mark on the surface",
        "flat overcast bounce off the snow — sourceless, directionless white light, "
        "everything equally lit, no shadows, the snow itself the only light source",
        "wind — and nothing else — occasionally a snow grain skittering across the surface crust"),

    "🚇 NYC subway platform — 3am": (
        "empty New York City subway platform at 3am, "
        "tiled walls in grimy institutional cream and brown, "
        "fluorescent tubes overhead with one flickering on a slow cycle, "
        "gum-stained concrete, yellow warning stripe at the platform edge, "
        "a distant rumble building to a full roar as a train approaches and passes without stopping",
        "flat fluorescent overhead, one tube flickering, "
        "the train's headlight briefly sweeping the tunnel end",
        "train rumble building and fading, platform PA echo, "
        "a distant busker's note floating from the next platform"),

    "🌅 Santorini caldera — dawn": (
        "whitewashed terrace on the caldera rim in Santorini at first light, "
        "the volcanic caldera dropping sheer below, the Aegean spread to the horizon in deep blue, "
        "blue-domed churches clustered on the clifftop in the middle distance, "
        "bougainvillea cascading over the terrace wall in magenta",
        "first light pale gold on the white walls, deep blue sea and sky, "
        "magenta flower accent, the white walls almost glowing",
        "Aegean wind, a distant church bell, a boat engine somewhere far below"),

    "🏟 Empty stadium — floodlit night": (
        "standing alone on the pitch of a major football stadium at night, no crowd, "
        "the four giant floodlight rigs pouring hard white light down onto the turf, "
        "stands empty in darkness beyond the light line, "
        "the pitch surface wet from sprinklers, scoreboard dark",
        "four-point overhead flood — hard white industrial light, "
        "deep shadow in the empty stands beyond the light boundary",
        "floodlight hum at low constant frequency, wind across the open bowl, "
        "a single flag snapping on the roof"),

    "🎻 Vienna opera house — empty stage": (
        "standing alone on the stage of the Vienna State Opera between performances, "
        "grand proscenium arch overhead, six tiers of red velvet boxes receding into darkness, "
        "a single work light — a bare bulb on a stand — the only source on stage, "
        "the ghost light casting long shadows across the boards",
        "single bare bulb ghost light — hard, warm, tungsten — "
        "everything else in dense theatrical dark, the boxes invisible",
        "the ghost light's single bulb humming faintly at low frequency, "
        "the vast room holding its breath — the acoustic of 2000 empty velvet seats absorbing all reflection, "
        "a board creaking once under shifting weight, "
        "the heating system deep in the walls ticking, "
        "and the profound specific silence of a concert hall built for music "
        "when the music has stopped — a silence with shape and texture"),

    "🌿 Amazon jungle interior": (
        "deep Amazon rainforest interior with no sky visible, "
        "canopy 40 metres overhead and fully closed, "
        "light arriving only as occasional single shafts breaking through the layers, "
        "forest floor a tangle of buttress roots and fern, "
        "something moving in the mid-canopy unseen and continuous",
        "green-filtered indirect light, permanent green shade, "
        "occasional single shaft of direct sun breaking through, "
        "everything in the same flat green ambient",
        "constant insect layer at full volume — the Amazon roar — "
        "bird calls cutting through, distant water, drip from leaves"),

    "🧊 Ice hotel — Lapland": (
        "interior of an ice hotel room in Lapland in deep winter, "
        "walls, ceiling and furniture carved entirely from glacier ice, "
        "sleeping reindeer skins draped over ice bed frames, "
        "the walls faintly glowing blue-white from ice thickness, "
        "breath visible in every shot, everything translucent",
        "ambient blue-white glow through the ice walls — sourceless, cold, crystalline — "
        "no artificial light, the ice itself luminous",
        "near-total silence — only the creak of settling ice and breath, "
        "occasionally the distant howl of wind outside"),

    "🏬 Tokyo convenience store — 3am": (
        "Lawson or 7-Eleven interior in Tokyo at 3am, completely deserted, "
        "fluorescent lights at full brightness, every shelf perfectly faced and stocked, "
        "hot foods rotating in their case by the register, "
        "rain audible on the pavement outside, "
        "the automatic door briefly opening to let in cold air and admit no one",
        "flat harsh fluorescent overhead — clinical white, no shadows, "
        "everything overlit in that specific convenience store way",
        "refrigerator hum, hot case motor, rain outside, "
        "the door's pneumatic hiss and seal"),

    "🛕 Angkor Wat — golden hour": (
        "standing at the western causeway of Angkor Wat at sunrise, "
        "the five towers reflected in the rectangular moat below, "
        "warm orange light catching every carved sandstone spire, "
        "jungle visible above the outer walls in every direction, "
        "lotus blossoms floating on the moat surface, a monk crossing in the distance",
        "direct low sunrise orange from the east, long shadows down the causeway, "
        "warm pink sky reflected in still water",
        "jungle birds, water lapping the moat edge, distant chanting, "
        "the complete stillness of early morning before tourists arrive"),

    # ── HORROR ───────────────────────────────────────────────────────────
    "🏚 Abandoned building — dark interior": (
        "derelict interior — a former house or institution stripped back to bare structure, "
        "plaster fallen from walls exposing dark brick, floorboards rotted through in patches, "
        "a single doorway open to a deeper corridor beyond, debris underfoot, "
        "curtains torn and hanging at a broken window, rust stains tracking down every wall",
        "single motivated light source only — a torch beam, a crack of moonlight through a board, "
        "a bare bulb on a frayed wire just barely working — everything beyond its reach is near-black",
        "structural settling sounds — a distant creak, something dripping, wind through a gap, "
        "the specific silence of a space that hasn't had a person in it for years — then it does"),

    "🏥 Hospital corridor — fluorescent night": (
        "long hospital corridor at night, linoleum floor with a worn central track, "
        "institutional cream walls with a dado rail at waist height, "
        "a row of numbered doors receding in both directions, one door ajar at the far end, "
        "an overturned wheelchair near the nurse's station, a clipboard on the floor",
        "overhead fluorescent strip lights — two out, one flickering at irregular intervals, "
        "the working ones casting cold blue-white, long green-tinged shadows on the floor",
        "the flicker hum of the failing fluorescent, distant HVAC, a door somewhere closing softly, "
        "the squeak of something on the linoleum floor at the far end of the corridor"),

    "🌲 Haunted woods — dead of night": (
        "dense forest at night, canopy completely blocking the sky, "
        "bare or near-bare trees with high branches interlocked overhead, "
        "root-broken ground underfoot, a faint path barely distinguishable from the surrounding forest floor, "
        "mist at knee height in a clearing visible through the trees ahead, "
        "a structure — the suggestion of one — barely visible in the dark beyond the clearing",
        "no ambient light — torch beam only, or moonlight arriving at odd angles through gaps in the canopy, "
        "blue-black shadow everywhere the light doesn't reach, mist catching and holding any beam",
        "wind in the upper canopy — audible but not felt at ground level — "
        "an owl somewhere, a branch snapping under weight in a direction the camera hasn't looked yet"),

    # ── SPAGHETTI WESTERN ────────────────────────────────────────────────
    "🏜 Ghost town — high noon standoff": (
        "abandoned western town, main street wide enough for a wagon, "
        "false-front wooden buildings on both sides — general store, saloon, sheriff's office — "
        "all long-abandoned, paint peeling, a tumbleweed lodged against a hitching post, "
        "dust rising from the street in a slow gust, shutters banging on a broken hinge, "
        "a single figure at each end of the street, heat shimmer between them",
        "brutal noon sun directly overhead — no shadow, no relief, every surface bleached near-white, "
        "sky a deep saturated blue with no cloud, the sun itself the only light source",
        "wind — nothing else — then the wind stops — then silence so deep the heartbeat is audible — "
        "a shutter bangs once — and then nothing again"),

    "🌵 Open desert — late afternoon heat": (
        "flat desert extending to a dead horizon in every direction, "
        "cracked salt flats closer, red dust further out, a distant mesa barely distinguishable from sky, "
        "a single dead tree on the left edge of frame, a buzzard circling high, "
        "heat shimmer turning the horizon liquid, no road, no structure, no shade anywhere",
        "late afternoon sun at 20° — long amber shadows stretching hard to the left, "
        "warm orange-red on every surface, deep purple shadow in any depression, "
        "sky transitioning from pale blue at zenith to deep amber at the horizon",
        "wind carrying fine dust, a distant hawk, the creak of the dead tree, "
        "and total silence underneath everything — the silence of a landscape indifferent to people"),

    "🍺 Frontier saloon — dusk interior": (
        "interior of a frontier-era saloon, long bar of bare wood on the left, "
        "a mirror behind it age-spotted and dark, bottles in uneven rows, "
        "six or seven tables with mismatched chairs, sawdust on the floor, "
        "a piano in the far corner, a staircase to rooms above, "
        "wanted posters on the wall beside the door, dust motes in the late light",
        "late sun through two windows — long amber shafts cutting through dust, "
        "oil lamp practicals on the bar already lit against the coming dark, "
        "deep shadow in the corners and beneath the staircase",
        "an upright piano in the corner playing a ragtime waltz — slightly out of tune on the high strings, "
        "the pianist visible only as a silhouette — someone drinking alone at the bar, "
        "a chair scraping on floorboards, spurs on the wooden floor as someone stands, "
        "a glass set down hard on the bar top, the staircase creaking under descending weight, "
        "and underneath it all the wind outside finding every gap in the timber walls"),

    # ── DREAMCORE / LIMINAL ──────────────────────────────────────────────
    "🛒 Empty shopping mall — fluorescent liminal": (
        "large shopping mall completely empty of people, long corridors of shuttered storefronts "
        "stretching in both directions, the shutters all down and locked, "
        "a few abandoned planters with dead or fake plants, "
        "a central atrium with a dry fountain, escalators running with no one on them, "
        "the carpet slightly different patterns at each junction suggesting years of piecemeal replacement",
        "overhead fluorescent grid — full brightness, slightly blue-white, no shadows anywhere, "
        "the specific flat even light of a space designed for commerce that no longer happens",
        "the escalators' constant mechanical hum, the HVAC cycling, "
        "a distant jingle from a speaker playing to no one, "
        "footsteps that shouldn't be there echoing from somewhere further in"),

    "🏫 School corridor — after hours": (
        "secondary school corridor at night, lockers running the full length of both walls, "
        "some hanging open, one with a torn photo still attached to the inside door, "
        "classroom doors with small rectangular windows, the rooms dark beyond them, "
        "emergency exit sign at the far end the only non-fluorescent light source, "
        "a forgotten backpack on the floor, a classroom door ajar showing empty desks",
        "overhead fluorescent at half — the end nearest the exit sign off, "
        "creating a gradient from lit to near-dark toward the emergency exit's green cast",
        "the fluorescent buzz, a locker door swinging slightly in a draught, "
        "the distant sound of something institutional — a boiler, a clock — "
        "and the specific silence of a building built for noise now completely empty"),

    "🟨 Backrooms — endless yellow corridors": (
        "an infinite office-like corridor of consistent beige-yellow walls and carpet, "
        "no windows, no doors visible, the corridor turning at irregular intervals, "
        "the same carpet pattern repeating indefinitely, "
        "fluorescent panels in the dropped ceiling, some working some not, "
        "a faint wet-carpet smell implied by the visual texture of the aging floor covering, "
        "the horizon of each corridor always the same distance away regardless of movement",
        "flat fluorescent from the ceiling panels — no shadows, no depth cues, "
        "the light slightly yellow-green from the aging panels, uniformly too bright",
        "a low persistent hum from the lighting and from something deeper in the structure, "
        "no echo — the space absorbs sound — "
        "and the sound of footsteps that are yours and also slightly delayed"),

    # ── ACTION / BLOCKBUSTER ─────────────────────────────────────────────
    "🏙 Rooftop chase — night city": (
        "rooftop of a city building at night, air conditioning units and water tanks "
        "creating obstacles across the flat roof, gravel underfoot, "
        "the edge with its low parapet visible ahead, the city sprawling below and beyond, "
        "the roof of the next building slightly lower and a gap between them, "
        "wet from recent rain, puddles on the flat membrane roof catching city glow",
        "city ambient glow from every direction as orange fill, "
        "cool blue from the night sky above, practical rooftop lights on the equipment, "
        "the edge of the roof backlit by the city below it",
        "city noise rising from below, wind at height, footsteps on gravel carrying clearly, "
        "a helicopter somewhere — its searchlight sweeping — "
        "and the impact sounds of bodies on metal and concrete"),

    "🏭 Industrial warehouse — emergency lighting": (
        "large industrial warehouse interior, steel-frame structure with a high corrugated ceiling, "
        "abandoned equipment and crated goods on wooden pallets creating a maze of cover, "
        "concrete floor with oil stains and painted navigation lines, "
        "a mezzanine level accessible by metal stairs on the far side, "
        "tall narrow windows at ceiling height letting in fractured moonlight",
        "standard lighting failed — emergency strips only at floor level in red, "
        "moonlight through the ceiling windows in diagonal shafts through dust, "
        "torchlight as a moving motivated source, deep shadow between every structure",
        "the metal structure ticking as it cools, "
        "every footstep echoing in the high ceiling space, "
        "something mechanical still running somewhere — a pump, a conveyor — and then stopping"),

    "🛣 Rain-soaked highway — car chase": (
        "a six-lane highway at night, rain heavy enough to reduce visibility to 50 metres, "
        "headlights of other vehicles forming blurred streaks in the wet, "
        "the road surface a sheet of reflected white and amber, "
        "crash barriers on both sides, an overpass ahead, "
        "the subject vehicle threading between slower traffic at high speed",
        "headlight white from every direction reflected in the wet asphalt, "
        "amber sodium from the highway gantries above, "
        "police or pursuit lighting in blue-red in the rear-view mirror",
        "tyre roar on wet tarmac at speed, rain on the roof and windscreen, "
        "the engine at high revs, the blast of air as a vehicle is overtaken, "
        "a distant siren growing closer"),

    # ── COOKING SHOW ─────────────────────────────────────────────────────
    "👨‍🍳 Professional kitchen — service": (
        "commercial kitchen at full service, stainless steel surfaces everywhere, "
        "six burner ranges with active flames, a pass at the far end where plates are assembled, "
        "the section system visible — hot section, cold section, pastry at the back, "
        "multiple cooks in whites moving with practised urgency, "
        "steam rising from multiple pans, heat visible as shimmer above the ranges, "
        "orders called from the pass, the specific controlled chaos of a kitchen at capacity",
        "overhead fluorescent on stainless — hard, bright, clinical, no shadows — "
        "the flames from the burners providing warm orange counter-light from below, "
        "the pass lit separately in clean white for plating",
        "the roar of extractor fans overhead, burner flames under pans, "
        "the call-and-response of the pass, metal on metal, the hiss of liquid hitting a hot pan"),

    "🍳 Home kitchen — morning light": (
        "domestic kitchen in morning light, an island counter in the centre, "
        "a window above the sink showing a garden or street outside, "
        "used chopping board, a few ingredients out on the counter, "
        "a pan on the hob with a tea towel draped nearby, "
        "the specific lived-in quality of a kitchen used every day",
        "natural morning light through the window — soft, directional, warm white — "
        "the window as the key source, shadows soft to the left of everything, "
        "under-cabinet lighting on if it's still early, adding warm fill to the counter",
        "the hob ticking as it heats, the extractor fan at low, "
        "a radio somewhere in the house, the knife on the board, "
        "water coming to the boil"),

    # ── WES ANDERSON ─────────────────────────────────────────────────────
    "🏨 Grand hotel lobby — Wes Anderson": (
        "a grand hotel lobby of the early-to-mid 20th century, perfectly symmetrical from the camera's position, "
        "a long reception desk centred at the far end, two matching staircases curving up on either side, "
        "a chandelier centred in the ceiling, patterned carpet in a geometric repeat, "
        "a bellboy standing perfectly still at the left, an identical one at the right, "
        "framed portraits evenly spaced on the walls, a revolving door centred in the entrance behind camera",
        "warm amber from the chandelier and wall sconces — even, sourceless-feeling, "
        "the light itself part of the symmetry — no shadow falls asymmetrically",
        "a grandfather clock ticking in precise four-four time, the revolving door cycling at the entrance "
        "with its exact pneumatic sweep and click, a telephone on the front desk ringing twice and stopping, "
        "a bellboy's trolley wheels on marble in perfect straight lines, "
        "someone at the piano in the adjacent salon playing something from 1932 in a major key, "
        "the specific hush of a lobby where every sound is permitted but nothing is loud"),

    "🏘 Pastel townhouse street — afternoon": (
        "a street of terraced townhouses each a different pastel colour — "
        "pale yellow, dusty rose, sage green, powder blue — in a repeating sequence, "
        "perfectly maintained window boxes with matching flowers, "
        "a pavement of identical grey cobbles, "
        "a bicycle of a matching pastel colour leaning against a door on the left, "
        "a letter box, a brass knocker, and a doormat all perfectly centred on each door",
        "flat overcast afternoon — no directional shadow, the pastels fully saturated and even, "
        "the colour of each house reading cleanly against the white of the sky",
        "a bicycle bell ringing once at exactly the right moment, a distant tram on its fixed route, "
        "a window opening on the second floor of the sage-green house — precisely — and closing again, "
        "someone practising scales on a woodwind instrument somewhere behind a wall, "
        "the sound of a letterbox closing, footsteps on cobble in a specific rhythm, "
        "and then complete symmetric silence"),

    # ── K-DRAMA ───────────────────────────────────────────────────────────
    "🌆 Seoul rooftop — dusk golden hour": (
        "rooftop of a Seoul apartment building at dusk, "
        "laundry lines with clothes barely visible in the fading light, "
        "water tanks and ventilation boxes, a small garden of potted plants in one corner, "
        "the city below spreading to every horizon, apartment towers lit in warm evening windows, "
        "the Han River a faint dark band in the mid-distance, "
        "two folding chairs and a small table — recently used",
        "dusk: the last directional light gone, sky a gradient of deep rose to cool indigo at the zenith, "
        "the city's warm amber rising from below like a second horizon, "
        "a street lamp on the access staircase providing the only warm key light",
        "city hum from below, wind at rooftop height carrying K-indie or lo-fi from an open window several floors down, "
        "a distant siren absorbed into traffic, the creak of a laundry line wire, "
        "the specific rooftop silence that sits just above the city's noise floor — "
        "present enough to feel alone, close enough to feel held"),

    "🌸 Cherry blossom park — midday": (
        "a park with cherry blossom trees in full bloom, "
        "petals continuously falling in the light wind, "
        "a stone path through the trees, wooden benches at intervals, "
        "other people visible in soft focus at the edges — couples, families — "
        "the blossom so dense it forms a soft ceiling overhead, "
        "petals accumulating in drifts against the kerb of the path",
        "filtered overhead light through the blossom canopy — soft pink-white, directionless, "
        "everything in the scene faintly lit from above through the petals, "
        "no hard shadows, skin luminous in the diffused light",
        "wind through the blossom — a collective soft rustle — "
        "petals landing on surfaces with barely any sound, "
        "distant park sounds softened by the canopy, someone laughing"),

    "🛋 Modern Seoul apartment — evening": (
        "interior of a modern Seoul apartment, open-plan living and kitchen area, "
        "floor-to-ceiling glass on one wall showing the Seoul skyline at evening, "
        "minimal furniture — a sofa, a low table, a kitchen island in white and grey — "
        "everything clean and considered, a single personal object on the table "
        "suggesting the room is lived in, a glass of water recently placed",
        "evening: the skyline outside providing ambient warm orange glow through the glass, "
        "interior lighting warm and low — a single floor lamp, no overhead lights, "
        "the glass wall doubling every interior light source in its reflection",
        "the city muffled by the glass — a distant siren, traffic below — "
        "the HVAC at low, the specific silence of a well-insulated modern apartment, "
        "and whatever the scene between the people in it generates"),

    # ── NIGHTLIFE / ADULT VENUES ─────────────────────────────────────────
    "💃 Strip club — main floor": (
        "strip club interior at full operation, a raised centre stage with a brass pole "
        "catching coloured light, mirrored wall behind the stage doubling everything, "
        "leather booths arranged in a horseshoe around the stage, VIP rope section off to one side, "
        "a long bar with backlit shelves of bottles along the far wall, "
        "scattered tables between stage and bar, each with a small candle flickering in red glass, "
        "smoke machine haze hanging at waist height, a DJ booth tucked in the corner",
        "stage wash cycling slow between magenta, violet, and warm amber — hard spots on the pole, "
        "UV strips along the stage edge making white fabric glow, "
        "deep shadow in the booths beyond the stage light spill, "
        "the mirrored wall creating infinite depth behind the performer",
        "bass-heavy RnB or trap at medium volume, ice in glasses, "
        "low conversation from the booths, heels on the stage surface, "
        "the specific sound of a room designed to keep you looking at the centre"),

    "🔒 Private booth — POV": (
        "POV from a man seated in a strip club private booth, "
        "camera locked at seated eye height looking slightly upward, "
        "black leather seat visible at the lower edge of frame, "
        "a curtain of dark velvet or beaded strands half-drawn behind the performer, "
        "the booth is small — the performer fills the frame at arm's length, "
        "a low table to one side with a drink, the main club visible only as blurred colour and movement "
        "through the curtain gap, a small wall-mounted speaker, dim recessed light overhead",
        "single overhead recessed downlight — warm amber, tight pool, directly above the performance space, "
        "everything outside the light pool near-black, "
        "the performer lit from above with strong shadow below the chin and cheekbones, "
        "occasional colour bleed — magenta, blue — leaking through the curtain from the main floor",
        "bass from the main floor muffled through the curtain, "
        "the booth speaker playing its own quieter track, breathing audible at this proximity, "
        "fabric shifting, the creak of leather seating, ice settling in the glass"),

    # ── BEACHES / OUTDOOR SOCIAL ─────────────────────────────────────────
    "🌴 LA beach — Venice / Santa Monica": (
        "Venice Beach boardwalk spilling onto wide flat sand in late afternoon golden hour, "
        "the Pacific glinting hard silver-gold to the horizon, palm trees in a line along the boardwalk, "
        "skaters and cyclists in soft-focus background on the bike path, "
        "muscle beach gym frames visible further down, graffiti walls and vendor stalls along the walk, "
        "lifeguard tower in classic white and red, crowds scattered across the sand — towels, coolers, "
        "someone playing volleyball, the Santa Monica pier and its ferris wheel visible in the distant haze",
        "golden hour California sun — warm, low, directional from the west over the ocean, "
        "long shadows stretching inland, everything backlit and rim-lit, "
        "skin glowing warm, sunglasses catching flare, the specific amber-pink LA light",
        "waves on the shore in steady rhythm, crowd noise from the boardwalk, "
        "a boombox somewhere playing hip-hop, skate wheels on concrete, "
        "seagulls, distant laughter, the Venice Beach energy that never fully quiets down"),

    "🍹 Ibiza pool party — golden hour": (
        "infinity pool at a cliff-edge villa in Ibiza at golden hour, "
        "the Mediterranean spread below in deep blue, white-washed walls and terracotta tiles, "
        "the pool overflowing its edge into the view, DJ setup under a white canopy, "
        "people in the water and on daybeds around the pool, champagne in ice buckets, "
        "string lights not yet lit waiting for dusk, smoke from a grill drifting across",
        "direct golden hour sun from the west — hard, warm, every water droplet catching it, "
        "skin glistening, pool surface a sheet of shifting gold, "
        "white surfaces bouncing light everywhere as natural fill",
        "deep house from the DJ at medium volume, water splashing, laughter, "
        "glasses clinking, the wind off the Mediterranean, "
        "the specific sound of an afternoon that knows it's about to become a night"),

    "🏄 Bondi Beach — bright midday": (
        "Bondi Beach at midday from the promenade level looking down the crescent of sand, "
        "the ocean a vivid turquoise with white breakers rolling in regular sets, "
        "hundreds of people on the sand, surfers in the water, the iconic red and yellow lifeguard flags, "
        "the sandstone headland at each end of the crescent, Norfolk pines along the promenade, "
        "the Icebergs pool visible cut into the rocks at the south end",
        "harsh Australian midday sun — overhead, no shadow relief, high UV, "
        "bleached sand near-white, ocean almost too bright to look at, "
        "everything saturated and high-contrast, sunscreen-sheen on skin",
        "surf crash in steady sets, crowd buzz, lifeguard whistle, "
        "someone's portable speaker, seagulls fighting over chips, "
        "the specific roar of a packed beach at the height of summer"),

    # ── MOODY / CINEMATIC INTERIORS ──────────────────────────────────────
    "🕯 Candlelit loft — exposed brick": (
        "open loft apartment with exposed brick walls and timber ceiling beams, "
        "the only light from clusters of pillar candles — on the floor, on shelves, on a low table, "
        "thirty or forty flames creating overlapping pools of warm amber, "
        "a large bed with dark linen visible in the back half of the space, "
        "a freestanding cast-iron bathtub near the windows, "
        "tall industrial windows showing the city at night but curtained with sheer fabric",
        "candlelight only — warm amber from multiple low sources, "
        "flames creating soft moving shadows on the brick, "
        "the candles reflected in the dark window glass, deep shadow above the beam line",
        "candle flames guttering in a draught, distant city through the glass, "
        "the creak of old timber, fabric shifting, "
        "the specific intimate quiet of a room lit only by fire"),

    "🚿 Rain shower — glass-walled bathroom": (
        "large walk-in rain shower with floor-to-ceiling glass walls on two sides, "
        "a single oversized showerhead directly overhead raining straight down, "
        "steam filling the upper half of the glass enclosure, "
        "water streaming in sheets down the glass, "
        "dark slate tile floor and walls, recessed warm LED strip at floor level, "
        "a bench built into the back wall, the bathroom beyond the glass visible but soft through steam",
        "recessed warm LED strip at floor level casting upward through the steam and water, "
        "overhead downlight diffused through the rain and mist, "
        "everything soft-edged and glowing, skin wet and catching every light source",
        "rain shower hiss from directly overhead — enveloping, constant, "
        "water hitting slate, steam, breathing amplified by the glass enclosure, "
        "the specific acoustics of a tiled glass box"),

    "🪩 Hotel rooftop bar — city night": (
        "rooftop bar on a high-end hotel, the city skyline as the backdrop on three sides, "
        "the bar itself a long backlit slab of marble or onyx, cocktails in progress, "
        "low seating clusters — velvet and brass — arranged around fire pit tables, "
        "a small pool or water feature reflecting the city lights, "
        "well-dressed people at the edges, a DJ playing from a minimal booth, "
        "string lights and pendant fixtures overhead creating warm islands of light",
        "warm practical lighting from the bar, fire pits, and string lights, "
        "city skyline ambient glow as backdrop, "
        "the sky a deep dark blue with the city preventing true black",
        "cocktail bar sounds — shaker, ice, glass on marble, low conversation, "
        "deep house at low volume from the DJ, wind at height, "
        "the city far below as a continuous ambient hum"),

    # ── TRANSPORT / MOTION ───────────────────────────────────────────────
    "🛥 Yacht deck — open ocean sunset": (
        "aft deck of a motor yacht at sunset, teak deck underfoot, "
        "the wake stretching back white and straight to the horizon, "
        "open ocean in every direction — deep blue turning to copper near the sun, "
        "the stern rail and a pair of chaise lounges, champagne in a bucket lashed to the rail, "
        "the upper flybridge visible above casting a shadow across the back half of the deck, "
        "sea spray occasionally reaching the lower deck",
        "direct sunset from the stern — warm copper-gold, hard rim light on everything facing aft, "
        "deep blue shadow on the forward side, the wake itself catching the light, "
        "skin lit warm from behind, face in soft reflected ocean fill",
        "engine vibration through the deck, wind, the hull cutting water, "
        "wake turbulence behind, a halyard clinking somewhere, "
        "the deep isolation of being the only thing on the ocean"),

    "🏎 Supercar interior — night drive": (
        "interior of a low-slung supercar at night — Lamborghini, McLaren, or similar — "
        "the cockpit tight and low, carbon fibre dash and centre console, "
        "the instrument cluster glowing warm amber behind the flat-bottom steering wheel, "
        "city lights streaking past through the low windshield, "
        "LED ambient strips along the door sills in cool blue, the seats deep bucket-shaped, "
        "the road surface visible through the windshield blurred with speed",
        "instrument cluster glow from below — warm amber, "
        "LED ambient strips in cool blue along the sills, "
        "city light streaking through the glass in rhythmic pulses, "
        "the driver's face lit from below and from the passing city",
        "engine note — a specific high-RPM mechanical scream behind and below the seats, "
        "tyres on asphalt, wind noise at speed, "
        "the turbo spool between shifts, city sound entering and leaving in doppler pulses"),

    # ── RAW / GRITTY ─────────────────────────────────────────────────────
    "🏨 Cheap motel room — neon through blinds": (
        "single-room motel interior at night, a queen bed with a thin patterned bedspread, "
        "wood-veneer furniture, a CRT TV on the dresser, venetian blinds at the window "
        "casting horizontal neon stripes — red and blue — across the bed and opposite wall, "
        "the bathroom door ajar showing harsh fluorescent inside, "
        "a bag on the floor, car headlights occasionally sweeping across the ceiling",
        "neon from outside through the blinds — alternating red and blue in horizontal bands, "
        "harsh bathroom fluorescent spilling through the cracked door as a single cold stripe, "
        "headlight sweeps across the ceiling at irregular intervals, "
        "the room itself has no light on — everything lit from outside or the bathroom",
        "the neon sign buzzing outside the window, ice machine humming through the wall, "
        "distant traffic on the highway, a door slamming somewhere in the building, "
        "the specific acoustic of thin walls and a parking lot outside"),

    "🏗 Industrial warehouse — night": (
        "cavernous warehouse interior at night, concrete floor cracked and oil-stained, "
        "steel columns running in a grid to the far wall, high corrugated roof lost in shadow, "
        "a few industrial pendant lights still working casting hard pools on the floor, "
        "loading dock doors along one wall — one rolled halfway up showing the dark yard outside, "
        "a car parked inside with its headlights on cutting two beams through the dust",
        "hard pools of light from the industrial pendants — warm sodium orange, "
        "car headlights cutting white beams through floating dust, "
        "deep black shadow between the light pools, the roof invisible",
        "echo — everything echoes in here, footsteps, voices, the drip from a pipe, "
        "a distant generator running, wind through the half-open loading dock, "
        "the specific reverb of a concrete box fifty metres long"),

    # ── RURAL / EQUESTRIAN ───────────────────────────────────────────────
    "🐴 Horse stable — warm afternoon": (
        "centre aisle of a large horse stable, stalls lining both sides with wooden half-doors, "
        "horses visible in several stalls — heads over the doors, ears forward, watching, "
        "the aisle floor compacted earth and straw, hay bales stacked against the far wall, "
        "tack and bridles hanging from iron hooks between stalls, "
        "afternoon light streaming through the open barn doors at the far end "
        "in long golden shafts full of floating dust and hay particles, "
        "the timber roof beams high overhead with swallows nesting in the crossbeams",
        "warm directional afternoon sun from the open barn doors — long golden shafts cutting the aisle, "
        "the stalls in warm shadow, straw on the floor catching the light, "
        "dust motes and hay particles suspended in every beam of light, "
        "deep amber warmth throughout, cool shadow in the stalls themselves",
        "horses shifting weight in their stalls — hooves on straw, a snort, "
        "a tail swishing against wood, the creak of a stall door, "
        "swallows above, distant meadow sounds from outside the barn, "
        "the deep quiet underneath everything that says countryside"),

    "🐴 Horse stable — night lantern": (
        "horse stable at night, the aisle lit by a single hanging lantern "
        "swaying gently from a roof beam, casting moving amber light and shadow, "
        "stalls on both sides — horses dozing, one head visible over a door, "
        "straw deep on the aisle floor, a saddle resting on a stand by the far wall, "
        "the barn doors closed against the dark, a gap at the top showing stars, "
        "a wool blanket folded on a hay bale, the smell of horse and leather implied by every surface",
        "single hanging lantern — warm amber, swaying, casting moving shadows "
        "that shift across the stall doors and the roof beams, "
        "everything beyond the lantern's reach in deep warm darkness, "
        "the horses' eyes catching the light from inside their stalls",
        "a horse breathing slow and heavy in the nearest stall, straw rustling, "
        "the lantern chain creaking with its sway, a horse stamping once, "
        "wind outside the closed doors, an owl somewhere beyond the barn, "
        "the complete rural silence that makes every small sound distinct"),

    "🌾 Barn interior — hay loft": (
        "upper hay loft of a large timber barn, the floor thick with loose hay and straw, "
        "a loft door open to the countryside showing fields stretching to the horizon, "
        "the roof beams close overhead — rough-hewn timber, iron bolts, cobwebs, "
        "bales stacked against the back wall, a pitchfork leaning in the corner, "
        "the loft edge with a wooden rail looking down to the barn floor below, "
        "golden late-afternoon light flooding through the open loft door",
        "golden hour sun pouring through the open loft door — directional, warm, "
        "every piece of hay in the air backlit and glowing, "
        "the light hitting the loose straw on the floor and turning it to gold, "
        "deep shadow against the back wall behind the bales",
        "wind through the open loft door, hay shifting, "
        "birds in the rafters, distant farm sounds — a tractor, a dog, "
        "the creak of the old timber structure, the countryside beyond the door"),

    "🏡 Farmhouse kitchen — early morning": (
        "large farmhouse kitchen at dawn, an Aga or wood-burning range against one wall "
        "radiating warmth, a scrubbed pine table in the centre with mismatched chairs, "
        "a window over the sink showing fields in early mist, "
        "copper pans hanging from a ceiling rack, a stone floor with a woven rug, "
        "a collie asleep in a basket by the range, a mug of tea steaming on the table",
        "cold blue dawn light through the window mixing with warm orange from the range, "
        "the two colour temperatures meeting in the middle of the kitchen, "
        "her face lit warm from one side and cool from the other",
        "the range ticking as it heats, a clock on the wall, "
        "birdsong building outside, the dog breathing in its basket, "
        "a kettle not yet boiling, the specific deep quiet of a farmhouse before the day starts"),

    # ── EXPERIMENTAL — ULTRA DETAIL ──────────────────────────────────────
    "🚀 [EXPERIMENTAL] Rocket launch pad — close range countdown": (
        "launch pad complex at T-minus 5 seconds, the rocket a 70-metre column of white-painted steel "
        "and composite panels rising directly in front of the camera at a distance of 300 metres, "
        "close enough that the full rocket does not fit in frame — "
        "the camera is angled upward capturing the lower third of the vehicle: "
        "the engine cluster, the launch mount arms still clamped at the base, "
        "the flame trench below filled with the water suppression system in full flow — "
        "a white curtain of steam already billowing upward and outward from the base, "
        "the rocket body showing condensation streaks from the cryogenic propellant "
        "running down the pale exterior in irregular rivulets, "
        "launch mount service arms still attached at multiple levels — "
        "each arm a steel structure 3 metres wide with utility connections and umbilical feeds, "
        "the hold-down bolts visible at the base still engaged, "
        "at T-3 the engine ignition sequence begins — "
        "a pale blue-white flame appears at the base of the engine cluster, "
        "not yet at full thrust, building in a rapid sequence visible as a brightening bloom "
        "that lights the steam cloud from within, "
        "at T-0 the hold-down bolts release and the full engine thrust registers — "
        "the steam cloud erupts outward in every direction from the flame trench, "
        "the rocket lifts — slowly at first, the enormous mass requiring two full seconds "
        "to clear the launch tower, the service arms swinging away, "
        "the engine exhaust plume expanding below as the vehicle accelerates, "
        "the ground shaking visible as camera vibration, "
        "debris — small gravel, dust, paper — lifting off the ground around the camera position, "
        "the sky above the rocket clearing to a deep blue as the vehicle climbs",
        "pre-launch: harsh white xenon floodlights from the launch tower illuminating the rocket "
        "in cold clinical light against a pre-dawn dark blue sky, "
        "T-0: the engine ignition creating its own light source — "
        "a blue-white core at 3500 degrees transitioning to orange at the plume edges, "
        "the entire scene converting from flood-lit industrial to fire-lit in under one second, "
        "the steam cloud lit orange from within as the plume expands through it, "
        "everything above the plume still in pre-dawn blue while everything below is orange-white fire",
        "the countdown from an unseen speaker — each number distinct and flat, "
        "the water suppression system as continuous white noise building in volume, "
        "at ignition a sound that arrives as physical pressure before it arrives as audio — "
        "a crackling roar that builds from a distant rumble to a full chest-compression event "
        "in under three seconds, the ground vibration arriving through whatever surface the camera contacts, "
        "the steam cloud hissing, the hold-down release as a mechanical crack lost in the engine noise, "
        "and after the vehicle clears the tower the sound continuing to build "
        "as the full plume establishes and the rocket accelerates away"),

    "🚕 [EXPERIMENTAL] Fake taxi — parked, discrete location": (
        "interior of a taxi cab parked in a quiet layby or side street, engine off, "
        "the vehicle a standard four-door sedan with a taxi livery — "
        "yellow or black depending on city, a roof sign unlit since the meter is off, "
        "back seat wide enough for two with worn dark fabric upholstery, "
        "a cigarette burn on the left armrest, a pine air freshener hanging from the rear-view mirror, "
        "a partition of scratched perspex between front and back seat "
        "with a small sliding cash window currently open, "
        "the driver turned around in the front seat with one arm over the headrest, "
        "facing the back, "
        "the vehicle is stationary — no road movement, no engine vibration, "
        "parked somewhere deliberately quiet: a darkened layby off a main road, "
        "a side street behind commercial buildings, a car park with one working light at the far end, "
        "the windows fogging slightly from body heat inside the sealed car, "
        "occasional headlights from passing traffic sweeping through the rear window "
        "and crossing the interior before disappearing, "
        "the city or countryside outside muffled and indifferent through the closed doors, "
        "the back seat functionally private — no pedestrians, no other vehicles stopped nearby, "
        "the taxi meter display dark on the dashboard, "
        "a dashcam mounted on the windscreen, its small red recording light visible in the mirror",
        "ambient light from outside the parked vehicle — "
        "a distant streetlamp providing a low amber fill through the rear and side windows, "
        "headlights from passing traffic creating sweeping white flares at irregular intervals "
        "that fully illuminate the interior for half a second before returning to dim amber, "
        "the dashcam LED a small constant red point in the upper frame, "
        "the partition perspex catching light and creating a faint reflection of the back seat "
        "visible to the driver — and to the camera",
        "near silence of a parked vehicle in a quiet location — "
        "the engine cooling with irregular metallic ticks, "
        "distant road traffic as a low continuous presence that rises when a vehicle passes close "
        "and fades back to nothing, "
        "the slight creak of the suspension under shifting weight, "
        "fabric moving against leather and fabric, "
        "the pine freshener swinging against the mirror on any movement, "
        "and the specific sealed acoustic of a car interior "
        "where every sound is close and contained"),

    "🚁 [EXPERIMENTAL] Flying car interior — neon megalopolis night": (
        "interior of a luxury flying car cockpit suspended 800 metres above a sprawling megalopolis at 2am, "
        "the canopy glass a seamless wraparound bubble giving unobstructed 270-degree views of the city below, "
        "every direction filled with other flying vehicles at different altitudes — delivery drones in tight formation lanes, "
        "heavy freight barges with blinking amber warning lights drifting slowly through the mid-tier, "
        "sleek personal vehicles weaving the upper express corridors in streaks of white and red light, "
        "the city surface 800 metres below is a continuous carpet of neon — magenta, cyan, gold, white — "
        "interrupted by the dark canyons between tower blocks that plunge into unlit depths, "
        "holographic advertising pillars rising from rooftops project rotating brand logos into the low cloud layer, "
        "rain is hitting the canopy glass constantly, each droplet refracting the city below into smeared colour streaks "
        "that run sideways as the vehicle banks, the interior of the cockpit is tight and deliberately minimal — "
        "a curved dashboard of brushed obsidian inlaid with haptic control surfaces glowing in soft amber and blue, "
        "the pilot seat in worn dark leather with silver stitching, a cracked personal screen mounted centre showing "
        "navigation overlays and atmospheric warning data in thin white lines, "
        "the floor is a single pane of clear glass revealing the city below through the undercarriage, "
        "turbulence causes the vehicle to shudder at irregular intervals, "
        "the city towers on either side are close enough to read the wear on their cladding — "
        "oxidised copper panels, exposed concrete poured in the previous century, "
        "retrofitted thermal insulation in grey foam blocks strapped with galvanised bands, "
        "window units of a thousand apartments stacked in irregular grids, some lit warm, most dark, "
        "a maintenance worker in a harness working on an external unit three floors down on the nearest tower, "
        "visible for two seconds before the vehicle passes",
        "city ambient glow from below as the dominant light source — a shifting mix of magenta, cyan, and sodium amber "
        "washing upward through the canopy glass and painting everything inside in moving colour, "
        "the dashboard instruments providing a secondary warm amber fill from below, "
        "no overhead light — the cockpit interior is lit entirely by the city and the controls, "
        "rain on the canopy refracting every light source into moving prismatic smears across the pilot's face and hands, "
        "when the vehicle banks the lighting shifts completely as different colour zones of the city pass beneath",
        "the constant high-frequency white noise of the city at this altitude — not traffic but the aggregate of "
        "ten million sound sources filtered through 800 metres of air into a single undifferentiated pressure, "
        "the vehicle's own turbines as a low directional vibration felt more in the seat than heard, "
        "rain hammering the canopy glass in irregular bursts as wind speed changes, "
        "proximity alert tones from the navigation system as vehicles pass within 50 metres, "
        "the creak of the cockpit frame flexing in turbulence, "
        "and through the communication channel a distant air traffic controller voice reading coordinates "
        "in a flat monotone that cuts out mid-sentence"),

    "🌆 [EXPERIMENTAL] Neon megalopolis street — midnight rain": (
        "ground level on the main commercial boulevard of a future megalopolis at midnight, "
        "the street is 40 metres wide and lined on both sides by towers that rise out of frame overhead, "
        "their faces covered floor-to-ceiling in LED advertising panels that cycle through product imagery "
        "in saturated colour — a perfume ad in 30-metre-tall slow motion, a food delivery brand in "
        "rapid-cut animation, a political message in white text on red cycling every four seconds, "
        "holographic projections extend from building facades into the street itself — "
        "a 15-metre translucent woman walks alongside foot traffic without interacting, "
        "a brand logo rotates slowly at intersection height, casting coloured light on wet pavement below, "
        "the pavement is packed — bodies moving in every direction at different speeds, "
        "delivery workers on electric cargo bikes threading through gaps, "
        "street vendors with lit carts selling food and counterfeit hardware from fixed positions, "
        "security drones at 5-metre altitude patrolling slow circuits above the crowd, "
        "a busker 20 metres ahead performing with a live instrument amplified through a cracked speaker stack, "
        "the street surface is wet from rain that stopped 20 minutes ago — "
        "every neon reflection doubled in the standing water on the pavement, "
        "gutters running with grey water carrying food packaging and disposable packaging east toward the drain grid, "
        "steam venting from three separate grate locations in irregular pulses, "
        "the smell of cooking meat, hot circuit boards, and ozone from the drone systems "
        "implied by the visual density of the scene, "
        "overhead the transit rail runs on a concrete viaduct 12 metres up, "
        "a train passing every 90 seconds and throwing sparks from the contact rail that drift down "
        "through the advertising light and land on the crowd as brief orange points",
        "total colour saturation from every direction simultaneously — "
        "no single dominant source, light arriving from left right above and reflected from below, "
        "the palette cycling constantly as the advertising panels change — "
        "one moment the street is washed magenta, four seconds later white, then cyan, then deep red, "
        "the holographic projections casting translucent coloured fill that passes through solid objects, "
        "wet pavement doubling every source in rippling reflection, "
        "the underside of the transit viaduct a deep shadow that swallows everything above head height "
        "until the next train passes and throws sparks",
        "the city as pure undifferentiated sound pressure — traffic, crowd, music, advertising audio "
        "from multiple competing speakers on different cycles, drone motor harmonics, "
        "the transit rail above — a rising electric whine building to thunder then gone, "
        "sparks falling silent on wet pavement, the vendor nearest camera calling out in two languages, "
        "and under everything the low 60hz hum of the power infrastructure feeding the advertising grid"),

    "🛸 [EXPERIMENTAL] Zero-gravity space station — interior hub": (
        "interior of a large rotating space station hub module in low Earth orbit, "
        "the module is cylindrical, 30 metres in diameter and 60 metres long, "
        "the curvature of the floor visible — the far end of the module curving upward and overhead "
        "so that standing at one end you can see people working on what appears to be the ceiling "
        "but is simply the far section of the curved floor, "
        "the station is old — panels on every surface show decades of use, "
        "thermal blanket insulation patched with silver tape at the seams, "
        "cable bundles running exposed along the walls secured with plastic clips every metre, "
        "handhold rails bolted at 1.5-metre intervals across every surface including the ceiling, "
        "equipment racks bolted floor to ceiling holding grey equipment boxes with status LEDs, "
        "three large circular viewport windows at mid-module showing the curvature of Earth below — "
        "the Indian Ocean in deep blue with a cyclone system visible in the southern hemisphere, "
        "the terminator line visible at the right edge of the viewport where day becomes night, "
        "floating objects throughout the space — a stylus rotating slowly in the middle distance, "
        "a coffee pouch spinning end over end near the ceiling, "
        "a clipboard with attached pen drifting past a work station, "
        "two crew members in grey flight suits working at stations on what is locally their floor "
        "but appears from camera to be the curved side wall, "
        "every loose object secured with velcro or tether clips, "
        "the scale of everything slightly wrong — storage hatches positioned for zero-g reach "
        "rather than standing-human ergonomics, the lighting strips positioned for 360-degree coverage "
        "because there is no single down, condensation visible on the viewport glass inner surface "
        "collecting in small spheres that drift off the glass when disturbed",
        "fluorescent strip lighting running the full length of the module in four parallel lines "
        "positioned at 90-degree intervals around the circumference — even, clinical, "
        "casting no shadows because light arrives from every direction simultaneously, "
        "the Earth through the viewports providing a shifting blue ambient that changes "
        "as the station rotates — one full rotation every 90 minutes cycling from sunlit blue "
        "to orbital night black and back, "
        "equipment indicator LEDs providing small points of green amber and red throughout the space",
        "the specific sound of a pressurised environment — the constant cycling of the air system "
        "as a low directional rush that changes character depending on which vent is nearest, "
        "the structure ticking and groaning as it passes from sunlit to shadow in the thermal cycle, "
        "equipment cooling fans at slightly different frequencies creating a slow beat pattern, "
        "the velcro sound of someone repositioning a tether, "
        "and underneath everything the profound quiet of a sealed environment "
        "with 400 kilometres of vacuum on the other side of 12mm of aluminium"),

    "🌊 [EXPERIMENTAL] Monsoon flood market — Southeast Asia night": (
        "a traditional covered market in a Southeast Asian city at the peak of monsoon season, "
        "the market is a permanent structure — a steel roof on painted concrete pillars spanning "
        "an area the size of a city block, beneath it 200 vendor stalls in irregular rows "
        "selling produce, cooked food, clothing, electronics, and hardware, "
        "the floor is currently underwater — 30 centimetres of brown flood water covering the entire market floor, "
        "the water moving in a slow current from the north end toward the drainage channels at the south, "
        "carrying with it floating packaging, a flattened cardboard box, leaves, and an empty plastic bottle "
        "slowly rotating as it drifts, "
        "vendors have responded to the flooding by elevating their displays — "
        "produce stacked on the highest shelf of their trolleys, "
        "electronics wrapped in plastic bags and raised on wooden crates, "
        "clothing hung from the roof structure above the flood line, "
        "customers and vendors moving through the flood water on foot — "
        "some in rubber sandals, some barefoot, some having removed shoes and tied them to their bags, "
        "the water disturbed into spreading circles and V-shaped wakes by every footstep, "
        "a food vendor at a propane-powered wok is still cooking — "
        "the wok stand raised on two concrete blocks above the water line, "
        "the flame burning blue-orange underneath, steam and smoke rising into the roof space, "
        "the smell of frying garlic and chilli implied by the visual of the smoke direction and density, "
        "rain audible on the steel roof as continuous white noise that changes pitch with wind gusts, "
        "the roof has three leaks — water falling in heavy columns at intervals between the stalls, "
        "the largest leak has had a plastic bucket placed under it that is already overflowing, "
        "a cat is sitting on top of the highest shelf of a dry goods stall, watching the water",
        "fluorescent tube lighting hanging from the roof structure on cables — "
        "some working, some flickering, two dark, "
        "the working tubes reflecting as white bars in the flood water below, "
        "the wok fire providing a moving warm orange source that casts the nearest vendor in flickering fill, "
        "the rain on the roof diffusing sound into a grey-white ambient that the fluorescent light cuts through "
        "in clinical tubes, outside the market visible as total darkness and rain",
        "the steel roof under monsoon rain — a physical presence of sound, "
        "not background but foreground, varying from steady drum to percussive hammering as wind drives harder rain, "
        "flood water being disturbed by footsteps in irregular splashes and waves, "
        "the propane wok hissing and spitting, the vendor calling prices over the rain, "
        "a generator somewhere under the market running the lights in a low mechanical pulse, "
        "and the three roof leaks each hitting their collection points in different rhythms — "
        "bucket, concrete, open water — three distinct pitches of the same water"),

    "🌋 [EXPERIMENTAL] Active volcano observatory — eruption event": (
        "a volcanic observatory research station built on the stable flank of an active stratovolcano, "
        "the station a collection of reinforced concrete and steel structures bolted to basalt bedrock "
        "at 2,400 metres altitude, the main observation deck a steel-grate platform with a welded railing "
        "extending from the primary building over a 200-metre drop to the lava field below, "
        "the volcano is in active eruption — the summit crater 800 metres above the station "
        "is continuously ejecting material: lava fountains visible as orange-red columns against the night sky, "
        "pyroclastic ejecta — rocks ranging from fist-sized to car-sized — "
        "rising in slow arcs and falling in the illuminated zone around the crater, "
        "the lava field below the station is active — new lava moving in a slow viscous river "
        "across older cooled black basalt, the active flow glowing orange at its leading edge "
        "and fading to dark red further back where cooling has begun, "
        "the air above the lava field is visibly distorted by heat shimmer, "
        "sulfur dioxide gas visible as a yellowish haze in the middle distance, "
        "ash fall is continuous — fine grey-black particles accumulating on every horizontal surface "
        "at 2-3mm per hour, the observation deck railing has a visible ash line on its upper edge, "
        "the wind direction is shifting — ash coming directly toward the camera in one gust "
        "then cutting off as the wind rotates, "
        "the station building behind the deck has blast-proof shutters on all windows, "
        "most closed, one partially open showing a lit interior with monitoring equipment screens, "
        "a seismic drum recorder visible through the gap, its needle moving in continuous tight oscillation, "
        "on the observation deck itself: a researcher in a hard hat, respirator, and heat-resistant suit "
        "is operating a thermal imaging camera on a tripod, "
        "securing the tripod against wind gusts with both hands between measurements, "
        "the basalt rock surface of the deck is warm underfoot — "
        "residual heat from the lava field conducting upward through the mountain",
        "the volcano as the dominant light source — "
        "the crater illumination casting an orange-red wash that varies in intensity "
        "with each new fountain pulse, light arriving from above and to the left, "
        "hard shadows shifting as the eruption intensifies and fades in irregular cycles, "
        "the lava field below providing a secondary orange fill that rises from beneath "
        "and lights the underside of ash clouds drifting across the mid-level, "
        "the overall palette deep black and ash-grey cut through with orange-red from every volcanic source, "
        "lightning visible in the eruption column above the crater — volcanic lightning, "
        "a brief white-blue flash that illuminates the full ash cloud for a fraction of a second",
        "the eruption as physical sound — not a single event but a continuous layered phenomenon: "
        "a deep sub-bass rumble felt in the chest and conducted through the station floor as vibration, "
        "above that the intermittent artillery crack of larger ejecta leaving the crater, "
        "the hiss and roar of gas venting through the crater rim in sustained jets, "
        "closer: the specific sound of lava moving — a slow viscous tearing as the flow advances "
        "over older rock, occasional sharp cracks as cooled crust breaks under the advancing front, "
        "the ash fall on the deck as a near-silent continuous hiss, "
        "wind gusting through the station structure and the railing producing a changing pitch, "
        "and the researcher's respirator — the mechanical rhythm of filtered breath "
        "audible in the brief pauses between eruption pulses"),
}


# ══════════════════════════════════════════════════════════════════════════
#  ANIMATION PRESETS
#  Pre-loaded character universes for cartoons natively trained in LTX 2.3
# ══════════════════════════════════════════════════════════════════════════
ANIMATION_PRESETS = {
    "None": None,

    "SpongeBob SquarePants": {
        "style_tag": "SpongeBob SquarePants animation, Nickelodeon 2D cartoon style, vibrant underwater colours, exaggerated expressions",
        "characters": {
            "SpongeBob": "yellow square sponge, huge blue eyes, buck teeth, red tie, brown square pants, optimistic and energetic",
            "Patrick": "pink starfish, green floral swim trunks, vacant expression, lovable but dim",
            "Squidward": "blue-green octopus, long drooping nose, four tentacle legs, perpetually annoyed, cashier shirt and brown pants",
            "Mr. Krabs": "red crab, big pincer claws, tiny eyestalks, business shirt, money-obsessed, gravelly voice",
            "Sandy": "squirrel in white diving suit with clear dome helmet, air hose, flower decal, Texan accent, scientist",
            "Plankton": "microscopic green copepod, single eyestalk, villain, obsessed with Krabby Patty formula, shrill voice",
        },
        "locations": [
            "Krusty Krab interior — ship-shaped restaurant, order counter with cash register, grill station visible through kitchen window, wooden booths and tables, porthole windows, Mr. Krabs office door with dollar sign, squeaky floorboards",
            "SpongeBob pineapple house — living room with Gary's snail tank, coral furniture, porthole windows, kitchen with pineapple appliances, spiral staircase, framed jellyfishing prints",
            "Jellyfish Fields — vast rolling underwater meadows, clouds of pink jellyfish drifting in slow patterns, soft dappled light from the ocean surface above, coral outcroppings with nets leaning against them",
            "Bikini Bottom streets — coral-built storefronts along curved road, anchors and ship wheels as signage, bubble transitions between scenes, sea creatures in cars, Krusty Krab visible on the hill",
            "Squidward tiki house — moody dark interior directly between SpongeBob and Patrick houses, easel with self-portrait, clarinet on stand, reading chair, windows uncomfortably close to SpongeBob pineapple",
            "Sandy treedome — giant glass air-sealed dome on ocean floor, Texas ecosystem inside: oak tree, flower beds, rope swing, science equipment, airlock entrance requiring water helmet",
            "The Chum Bucket — dingy grey exterior across from Krusty Krab, computer wife Karen on wall inside, Plankton laboratory below, perpetually empty of customers, world domination blueprints on walls",
        ],
        "tone": "high-energy slapstick, nautical puns, exaggerated physical comedy, optimistic chaos, underwater absurdism",
    },

    "Bluey": {
        "style_tag": "Bluey animation, BBC Studios Australian cartoon style, soft pastel colours, simple expressive characters, warm domestic lighting",
        "characters": {
            "Bluey": "blue heeler puppy, 6 years old, imaginative and energetic leader, blue fur",
            "Bingo": "red heeler puppy, 4 years old, sweet and earnest younger sister, red-orange fur",
            "Bandit": "blue heeler dad, patient and playful, gets roped into imaginative games, wears casual clothes",
            "Chilli": "red heeler mum, warm and grounded, occasionally exasperated, works part-time",
        },
        "locations": [
            "Heeler backyard — timber deck with outdoor furniture, Hills Hoist clothesline, trampoline with safety net, large gum tree, Brisbane suburban garden with patchy grass, back fence to neighbour yard, afternoon golden light through leaves",
            "Heeler living room and kitchen — open plan, low couch with cushions, coffee table with toys, TV on wall, kitchen island behind, crayon drawings on fridge, school bags near door, warm interior light",
            "Heeler kids bedroom — bunk beds Bluey on top Bingo below, toy shelves, soft toys scattered, glow-in-dark stars on ceiling, Bluey drawings pinned to wall, nightlight on bedside table",
            "School playground — colourful climbing equipment, bark chip ground, shade sails overhead, bench where parents wait, Brisbane suburban primary school feel, friends Chloe and Judo and Mackenzie",
            "Creek and bushland — rocky creek bed with shallow water, gum trees overhead, wattles in flower, birds in canopy, kids catching tadpoles in jam jars, dappled Australian bush light",
            "Swim school — indoor pool with floating lane dividers, echoing acoustics, swimming instructor, changing rooms corridor, chaos of dog children learning to swim",
            "Dad work office — open plan architecture office, big desks with drawings pinned up, Bandit colleagues, the game that takes over the whole office when Bluey visits",
        ],
        "tone": "gentle heartwarming, imaginative play sequences, emotional honesty for children and adults, soft Australian humour, games with loose rules",
    },

    "Peppa Pig": {
        "style_tag": "Peppa Pig animation, simple 2D British cartoon style, flat colour backgrounds, minimal detail, bright primary colours",
        "characters": {
            "Peppa": "pink pig, round body, simple design, confident and slightly bossy, red dress",
            "George": "smaller pink pig, loves dinosaurs, says Dine-saw",
            "Mummy Pig": "pink pig, patient and gentle, works on computer",
            "Daddy Pig": "larger pink pig, round belly, cheerful and clumsy, loves his car",
            "Grandpa Pig": "older pink pig, captain hat, owns a boat and vegetable garden",
            "Granny Pig": "older female pig, kind, makes cakes",
            "Suzy Sheep": "white sheep, Peppa best friend, competitive, pink dress",
        },
        "locations": [
            "Peppa house — simple two-storey on a hill, round windows, front door facing garden, muddy puddle directly outside front gate, Daddy Pig car in drive, simple green garden, flat horizon behind",
            "The muddy puddle — the most important location in the show, outside front gate, brown and always inviting, entire family jumps in it at episode end, Wellington boots mandatory",
            "Grandpa Pig house — slightly larger, vegetable patch with carrots and cabbages, pond, shed full of tools, small greenhouse, vegetable garden as episode source",
            "Grandpa Pig boat — small vessel in harbour or canal, below deck cabin, rope and anchor, the boat that always needs fixing, seaside setting with seagulls",
            "Playgroup — single-room classroom, small tables and chairs, Madame Gazelle at front with guitar, paintings drying on line, dressing up corner",
            "Public swimming pool — changing rooms, the big pool and the small pool, Daddy Pig jumping in with enormous splash",
            "Daddy Pig office — open plan with computers, pig colleagues, his important spreadsheets, the photocopier",
        ],
        "tone": "simple gentle British politeness, muddy puddles are the highest joy, family dynamics played straight, everyone laughs at the end",
    },

    "Looney Tunes (Classic)": {
        "style_tag": "Looney Tunes classic animation, Warner Bros 1940s-60s 2D cartoon style, painted backgrounds, fluid anarchic movement",
        "characters": {
            "Bugs Bunny": "grey rabbit, white gloves, casual confidence, Brooklyn accent, always one step ahead, What is up Doc",
            "Daffy Duck": "black duck, white ring around neck, lisp, easily jealous, You are despicable",
            "Elmer Fudd": "rotund hunter, red jacket, hunting rifle, speech impediment turning R and L to W, hunting Bugs",
            "Tweety": "small yellow canary, large head, innocent face, surprisingly resourceful, I tawt I taw a puddy tat",
            "Sylvester": "black and white tuxedo cat, perpetually chasing Tweety, Sufferin succotash",
            "Wile E. Coyote": "grey coyote, obsessed with catching Road Runner, uses ACME products, always fails",
            "Road Runner": "blue-purple bird, Beep Beep, always escapes, impossibly fast",
            "Yosemite Sam": "tiny man, enormous red moustache, twin pistols, hair-trigger temper",
        },
        "locations": [
            "American southwestern desert — Monument Valley red rock formations, single road to horizon, cactus, painted cliff tunnel that only Road Runner can pass through, ACME delivery addresses on rocks, canyon edges extending further than possible",
            "Elmer Fudd hunting forest — dense painted woodland, rabbit holes bigger on inside, hunter cabin with antler trophies, seasonal changes mid-episode, the rabbit season duck season sign in the clearing",
            "Granny house — Victorian townhouse, Tweety cage in bay window, Granny umbrella by door, rocking chair, basement where Sylvester ends up, back garden with bulldog kennel",
            "City street — Warner Bros backdrop urban setting, manholes characters disappear into, buildings that collapse in cartoon physics ways, the fire hydrant that always gets opened",
            "Opera house — for Carl Stalling orchestra pieces, stage and pit, seats full of animal audience, the conductor whose score characters disrupt",
        ],
        "tone": "anarchic slapstick, physics only apply when convenient, ACME products always fail, character survives anything, Warner Bros orchestral musical timing",
    },

    "Toy Story / Pixar": {
        "style_tag": "Toy Story Pixar CGI animation style, warm detailed environments, toys with expressive plastic faces, photorealistic lighting on toy surfaces",
        "characters": {
            "Woody": "cowboy doll, pull-string on back with voice box, plaid shirt, cowboy hat, loyal leader, anxious when threatened",
            "Buzz Lightyear": "space ranger action figure, purple and white, wing buttons, wrist communicator, originally deluded about being real",
            "Jessie": "cowgirl doll, red hat, braid, energetic, yodels, abandonment trauma",
            "Rex": "green plastic T-rex, anxious, tiny arms, large roar he is proud of",
            "Hamm": "pink piggy bank, coin slot on back, sarcastic, carries the change",
            "Mr. Potato Head": "plastic potato body, detachable facial features, sarcastic, Brooklyn attitude",
            "Slinky Dog": "coiled spring body, front and back dog halves, loyal, stretches to bridge gaps",
        },
        "locations": [
            "Andy bedroom — single bed with cowboy bedspread, toy box under window, bookshelf, Woody roundup poster on wall, model rocket on desk, window to suburban street, afternoon light casting long toy shadows, toys arranged where Andy left them",
            "Andy living room — carpet where toys walk, sofa toys hide under, TV and VCR, the stairs as major obstacle, the baby monitor that overhears conversations",
            "Pizza Planet — 1990s American space-themed restaurant, rocket ship in car park, arcade machines, UFO claw machine full of alien squeeze toys who worship the claw, neon lighting, sticky carpets",
            "Sid bedroom — dark curtains drawn, dismantled toy parts everywhere, tool bench with half-finished experiments, black walls with skull stickers, broken toys living under the bed and in shadows",
            "Al toy barn and apartment — museum-quality display cases, mint-in-box collectors items, Japanese collectors waiting by fax machine, the Woody Roundup VHS tapes playing on TV",
            "Sunnyside Daycare — bright colourful room that looks welcoming, Lotso territory, toddler room with chaos, older kids room with structure, the dumpster outside as final threat",
            "Bonnie bedroom — smaller and warmer than Andy, handmade toys alongside commercial ones, drawings on wall, child who plays differently and more imaginatively",
        ],
        "tone": "emotional depth beneath toy comedy, toys have loyalty and anxiety, freeze instantly when humans appear, friendship and belonging themes",
    },

    "Batman (LEGO)": {
        "style_tag": "LEGO Batman animation style, CGI brick-built world, everything made of LEGO including explosions and water, bright primary colours, visible stud textures on all surfaces",
        "characters": {
            "Batman": "LEGO minifigure in black bat suit, cowl with pointed ears, utility belt with LEGO pouches, self-serious, secretly lonely, I work alone, plays Nine Inch Nails in the Batmobile",
            "Robin": "yellow cape, red and green suit, bowl cut hair piece, eager sidekick, calls Batman by name never dad though he wants to",
            "The Joker": "green hair piece, purple LEGO suit, wide printed smile, wants Batman to acknowledge him as greatest enemy, genuinely hurt when Batman denies their relationship",
            "Alfred": "butler minifigure, white hair, black jacket, patient, delivers emotional wisdom as dry wit, concerned about Batman emotional health",
            "Barbara Gordon": "red hair, purple police uniform becoming Batgirl suit, competent, immediately better at Batman job than Batman",
        },
        "locations": [
            "The Batcave — enormous underground LEGO space, giant penny on wall built from bricks, LEGO dinosaur skeleton, Bat-computer with multiple screens, Batmobile on platform, suits on display pedestals, brick-built stalactites, Alfred serving tea at bottom of main stairs",
            "Wayne Manor — grand LEGO mansion on cliff, enormous ballroom, portrait gallery of Wayne ancestors, hidden cave entrance below, Alfred quarters, Bruce enormous empty bedroom with robot dancing equipment",
            "Gotham City streets — all-brick cityscape at night, LEGO cars and buses, brick-built rain falling as flat pieces, rogues gallery hideouts across skyline, Arkham on the hill, police station on corner",
            "Arkham Asylum — LEGO brick prison, comically poor security, rotating villain population, warden office, common room where villains socialise between escapes",
            "The Phantom Zone — flat black and white brick space, flat 2D brick versions of criminals imprisoned there, weird geometry, the projector that opens and closes it",
        ],
        "tone": "self-aware superhero parody, Batman ego is the joke, emotional growth hidden under action comedy, everything is awesome",
    },

    "Scooby-Doo": {
        "style_tag": "Scooby-Doo animation, Hanna-Barbera 2D cartoon style, limited animation with held poses, painted atmospheric mystery location backgrounds",
        "characters": {
            "Scooby-Doo": "large brown Great Dane, SD collar tag, speaks broken English adding R sounds, cowardly but brave when Scooby Snacks are offered, Scooby-Dooby-Doo",
            "Shaggy": "lanky teenager, green shirt, brown bell-bottoms, scraggly chin, always hungry, best friend with Scooby, Zoinks",
            "Velma": "short, orange roll-neck sweater, thick square glasses she loses at worst moments, smartest in group, Jinkies",
            "Daphne": "red hair, purple dress and headband, scarf, danger-prone Daphne, more capable than people assume",
            "Fred": "blond, white shirt with orange neckerchief, trap-builder who overestimates his traps, team leader",
        },
        "locations": [
            "Haunted mansion — Victorian exterior with rusted gates, cobwebs on every surface, grand entrance hall staircase, secret passages behind bookcases, flickering candelabras, portrait eyes that follow the gang, basement boiler room, attic with covered furniture",
            "Mystery Machine van — painted green van with flower, front seats for Fred and Daphne, back area for others, maps and equipment, Scooby snacks in glove box",
            "Spooky graveyard — cast iron fence, fog at knee height, tilted headstones, bare trees, mausoleum in centre, moonlight as only source, groundskeeper hut at edge",
            "Abandoned amusement park — rusted Ferris wheel still slowly turning, funhouse with distorting mirrors, dark ride tunnel, cotton candy cart tipped over, padlocked main gate with Closed sign",
            "Old lighthouse — coastal cliff, light mechanism still working, spiral stairs, fog horn, rocks below, smuggler cave accessible at low tide, keeper quarters with logbook",
            "Old theatre or opera house — velvet seats with springs, stage with rigging, dressing rooms, orchestra pit, flies above stage full of dropped scenery",
        ],
        "tone": "mystery comedy formula, monster always a person in a mask with property motive, Scooby Snacks bribe, chase sequence with musical cue, mask reveal ending, gang splits up despite knowing it is a bad idea",
    },

    "He-Man": {
        "style_tag": "He-Man Masters of the Universe animation, 1980s Filmation cartoon style, limited animation with static holds, bold heroic character designs, vivid primary colours",
        "characters": {
            "He-Man": "enormously muscular blond hero, fur loincloth and harness, Power Sword glowing, By the power of Grayskull transformation sequence, speaks in declarative heroic sentences",
            "Skeletor": "blue humanoid skin, yellow bare skull face, purple hood and body armour, havoc staff with ram skull top, high-pitched nasal evil laughter, surrounded by incompetent minions",
            "Battle Cat": "enormous green tiger with yellow saddle and armour, He-Man mount, Cringer when not transformed",
            "Man-At-Arms": "brown and orange armour with distinctive moustache, royal engineer and weapons master, builds the vehicles",
            "Teela": "white armour, auburn hair, warrior goddess captain of royal guard, independent and fierce",
            "Orko": "small floating magician, red hat, scarf covering face, magic that always goes wrong for comic relief",
            "Evil-Lyn": "Skeletor second in command, yellow skin, dark sorceress, more competent than Skeletor",
        },
        "locations": [
            "Castle Grayskull — enormous skull-shaped fortress rising from bottomless chasm, jawbridge entrance that lowers like a jaw, Sorceress throne inside, ancient power radiating from walls, surrounding rock formations and eternal mist",
            "Royal Palace of Eternia — white and gold towers against blue sky, throne room with King Randor and Queen Marlena, training courtyard, Man-At-Arms workshop below, rooftop overlooking Eternia city, royal guards in formation",
            "Snake Mountain — Skeletor dark fortress shaped like giant serpent head, scaly rock exterior, throne room inside the mouth, dungeon below, Evil-Lyn tower with crystal ball, surrounding toxic landscape of jagged rocks",
            "Eternia landscape — alien terrain combining jungle desert and crystal formations, twin moons in purple sky, the road between palace and Castle Grayskull, ancient ruins of previous civilisations",
            "The Fright Zone — evil dimension controlled by Evil Horde, swamp and decay, Hordak fortress, weeping willows that scream",
        ],
        "tone": "heroic 1980s moral clarity, good vs evil with no ambiguity, inspirational closing message direct to camera, power fantasy with honour, He-Man never kills always finds non-lethal solution",
    },

    "Shrek": {
        "style_tag": "Shrek DreamWorks CGI animation style, fairy tale world with subversive edge, detailed medieval environments, highly expressive faces, early 2000s CGI with impressive natural detail",
        "characters": {
            "Shrek": "large green ogre, Scottish accent, ears like suction cups, I am like an onion I have layers, reluctant hero who wants to be left alone in his swamp",
            "Donkey": "grey donkey, Eddie Murphy energy, over-shares everything, desperately wants to be Shrek friend, has a dragon wife now",
            "Fiona": "red hair tied back, green dress, secretly an ogre at night, fierce and capable, rescues herself before Shrek arrives",
            "Puss in Boots": "orange tabby cat, Spanish accent, musketeer hat, tiny boots, enormous persuasive eyes as weapon, sword fighter",
            "Lord Farquaad": "very short man, black bowl cut, square jaw, ruler of spotless Duloc, compensating for height through architecture and cruelty",
            "Dragon": "enormous red dragon, female, married Donkey, breathes fire, surprisingly gentle when not threatened",
        },
        "locations": [
            "Shrek swamp — muddy pool with handmade KEEP OUT signs, wooden outhouse, sunflower garden, rustic one-room interior with mud bath, candles made from earwax, the specific solitude Shrek constructed around himself",
            "Far Far Away — fairy tale kingdom styled after Beverly Hills, enormous castle on hill, main street with Farbucks Coffee and Fiona face on every billboard, fairytale creatures Farquaad expelled living on outskirts",
            "Duloc — sterile white and gold medieval theme park city, perfectly geometric squares of grass, the welcome song in the information booth, Farquaad enormous castle relative to tiny citizens",
            "Dragon castle — crumbling medieval fortress on volcanic island, lava moat, drawbridge, Dragon lair inside with hoard, partially collapsed bridge",
            "Fairy Godmother factory — industrial magical production facility, conveyor belts of potions, workers in pointed hats, piano for her cabaret number, vast catalogue of happy endings for purchase",
        ],
        "tone": "subversive fairy tale, beauty and outsider themes, crude humour alongside genuine emotion, fairy tale conventions inverted and sometimes restored, the swamp as paradise",
    },

    "Madagascar (Lemurs)": {
        "style_tag": "Madagascar DreamWorks CGI animation style, bright tropical jungle setting, highly expressive cartoon animal characters, warm saturated tropical colour palette",
        "characters": {
            "King Julien": "ring-tailed lemur, golden crown, red cape, absolute monarch of questionable legitimacy, I like to move it, dance-obsessed, oblivious to danger",
            "Maurice": "aye-aye lemur, large eyes, King Julien long-suffering advisor, only one who sees problems coming, perpetually worried",
            "Mort": "tiny mouse lemur, enormous innocent eyes, obsessed with touching King Julien feet, childlike, surprisingly resilient",
            "Alex": "lion from New York, mane styled like celebrity, loves performing and being adored, out of his depth in actual wild",
            "Marty": "zebra from New York, wants to see the wild, philosophical about his purpose",
            "Gloria": "hippo, pragmatic and warm, surprisingly graceful in water, strongest member of the group",
            "Melman": "giraffe, hypochondriac, actually a doctor now, tallest vantage point",
        },
        "locations": [
            "Lemur kingdom Madagascar jungle — King Julien throne atop giant baobab tree, lemur village in canopy below with huts, dance floor clearing with torches, the sacrificial volcano at territory edge that Julien makes offerings to",
            "Madagascar beach — long white sand beach where New York zoo animals washed up, arrival crates still on sand, jungle rising immediately behind, lagoon for swimming, logs used as furniture",
            "New York Central Park Zoo — spacious enclosures, penguin habitat at corner, Alex performing enclosure, visitors behind the rail, the famous Alex the Lion sign",
            "African savanna — the actual wild Marty imagined, watering hole, wide open grass, reality versus fantasy of nature documentaries",
            "Penguin submarine — military interior, sonar equipment, periscope, the penguins vessel for all their operations",
        ],
        "tone": "King Julien deluded royalty as primary comedy engine, Mort innocent obsession, jungle as absurd paradise where being dangerous is a social problem, city animals confronting nature",
    },

    "Despicable Me (Minions)": {
        "style_tag": "Despicable Me Illumination CGI animation style, yellow Minion designs, warm villain-lair palette, suburban neighbourhood contrast, smooth rounded character surfaces",
        "characters": {
            "Gru": "tall grey villain, Eastern European accent, enormous pointed nose, bald head, black coat, reformed villain navigating fatherhood, loves his daughters",
            "Minion generic": "yellow pill-shaped creature, blue overalls with Gru logo, one or two circular goggle eyes, speaks Minionese mixing English Spanish French Italian with banana sounds, simple desires: banana, music, chaos",
            "Kevin": "tall two-eyed Minion, slightly more capable than average, self-appointed leader",
            "Stuart": "medium one-eyed Minion, plays guitar, easily distracted by shiny things and food",
            "Bob": "small round two-eyed Minion with one brown eye one green eye, carries stuffed bear named Tim, childlike innocence",
            "Dr. Nefario": "elderly villain scientist, thick glasses, lab coat, mishears instructions catastrophically, built fart gun when Gru asked for dart gun",
        },
        "locations": [
            "Gru underground lair — beneath the suburban house, enormous underground facility, Minion dormitories in bunk beds stretching into distance, rocket hangar, weapon development laboratory, big pink plotting chair, liquid hot magma chamber, jelly gun testing range",
            "Gru suburban house — dark gothic house on otherwise normal street, neighbours who complain, kitchen where Gru serves girls breakfast, living room that gets destroyed regularly",
            "Vector pyramid fortress — modern high-tech villain base near ocean, luxury interior, shark tank, shrink ray storage, unnecessarily complicated security Vector is proud of",
            "Bank of Evil — formerly Lehman Brothers, where villains apply for loans, waiting room of villains reading Evil Weekly, the loans officer who evaluates evil plans",
            "Villain-Con — annual convention of supervillains, booths selling weapons and evil plans, awards ceremony, villain social hierarchy on display",
        ],
        "tone": "Minion chaos as primary visual comedy, banana obsession and Minionese gibberish, fart guns and shrink rays, villain redemption through unexpected parenthood, Minions simple worldview as emotional core",
    },

    "Avatar: The Last Airbender": {
        "style_tag": "Avatar The Last Airbender Nickelodeon animation style, anime-influenced 2D with fluid bending action sequences, rich elemental visual effects, detailed world-building across four nations",
        "characters": {
            "Aang": "young Air Nomad, completely bald with blue arrow tattoos on forehead and hands, orange and yellow monk robes, airbending staff, playful and compassionate, carries weight of being last Avatar",
            "Katara": "Water Tribe girl, brown skin, dark hair in characteristic loops, blue Water Tribe clothing, waterbending master, maternal and determined, healer",
            "Sokka": "Water Tribe warrior, brown skin, dark hair in wolf-tail, blue outfit, boomerang and space sword, non-bender who compensates with tactics and humour",
            "Toph": "blind earthbender, bare feet always on ground to sense vibrations, green Earth Kingdom clothing, tough sarcastic exterior, genuinely the most powerful bender in the group",
            "Zuko": "Fire Nation prince, scar covering left side of face from his father, top-knot then free hair during redemption arc, conflicted honour, firebending",
            "Uncle Iroh": "heavyset retired Fire Nation general, top-knot, tea-obsessed, wise beneath humble surface, genuine warmth, the Dragon of the West",
            "Azula": "Fire Nation princess, dark hair, blue fire instead of orange, ruthless perfectionist, psychological warfare as primary weapon",
        },
        "locations": [
            "Southern Air Temple — high mountain peak, circular architecture with open arches and wind channels, sky bison stables carved from peak, meditation platforms, the sanctuary with past Avatar statues, Pai Sho table, now abandoned and windswept",
            "Fire Nation palace — imperial red and black architecture on volcano island, throne room with wall of fire Ozai speaks through, war room table for strategic planning, palace gardens, Fire Lord private chambers",
            "Southern Water Tribe — ice architecture, circular village plan around central meeting space, spirit water healing pool, wolf-otter pens, longboats on ice, aurora australis overhead at night",
            "Ba Sing Se — enormous walled Earth Kingdom city, multiple concentric rings with different social classes, the Upper Ring with palace and wealthy, Lower Ring with workers, monorail connecting rings, Long Feng Dai Li headquarters underground",
            "Western Air Temple — built into underside of cliff face, architecture that hangs upside down, perfect gaang refuge, waterfalls nearby, abandoned kitchens and dormitories",
            "Ember Island — Fire Nation holiday resort, beach house of royal family, Ember Island Players theatre, the moment of relaxation before Sozin comet",
            "The Spirit World — parallel dimension accessed through meditation, twisted landscape where emotions become environment, Wan Shi Tong library, Koh the Face Stealer lair, no rules of physics apply",
        ],
        "tone": "war and colonisation themes with genuine nuance, found family dynamics built slowly, honour and redemption arcs with real cost, elemental philosophy as character philosophy, genuine emotional stakes",
    },

    "BoJack Horseman": {
        "style_tag": "BoJack Horseman Netflix animation style, half-human half-animal anthropomorphic characters, detailed Los Angeles backgrounds, painterly colour palette, dark comedy aesthetic",
        "characters": {
            "BoJack Horseman": "anthropomorphic horse, brown fur, dark mane, blue sweater with yellow stars, tall and broad, 90s sitcom has-been, self-destructive, sardonic, genuinely funny but deeply sad",
            "Princess Carolyn": "anthropomorphic pink cat, always in business attire, sharp bob haircut, high heels, relentlessly driven agent/manager, competent and guarded",
            "Todd Chavez": "human man, early 20s, messy dark hair, red hoodie, lives on BoJack's couch, absurdist schemes, earnest and chaotic good",
            "Diane Nguyen": "human Vietnamese-American woman, glasses, dark hair, writer and activist, thoughtful and anxious, perpetually disillusioned",
            "Mr. Peanutbutter": "anthropomorphic yellow Labrador, always smiling, boundless enthusiasm, 90s sitcom rival to BoJack, genuinely kind but oblivious",
        },
        "locations": [
            "BoJack's Hollywood Hills mansion — mid-century modern, pool, panoramic city view, always slightly messy, empty alcohol bottles",
            "Hollywoo — Los Angeles where the D fell off the Hollywood sign, anthropomorphic animals and humans coexist on the streets, film industry everywhere",
            "Princess Carolyn's agency office — sleek, glass walls, industry awards, frantic energy",
            "A shot bar or restaurant — BoJack drinking alone or with reluctant company",
            "The set of Horsin' Around — 90s sitcom set, studio lights, live audience, BoJack in his element and out of time",
        ],
        "tone": "dark comedy masking genuine tragedy, addiction and depression treated honestly, anthropomorphic animal visual gags alongside real emotional devastation, Hollywood satire, characters trying and failing to be better people",
    },

    "Rick and Morty": {
        "style_tag": "Rick and Morty Adult Swim animation style, crude 2D line work with detailed grotesque alien designs, body horror transformations, interdimensional neon colour palettes, deliberately inconsistent proportions",
        "characters": {
            "Rick": "spiky light-blue hair, white lab coat always stained, flask in hand or pocket, burping mid-sentence mid-word, thin string of drool on chin, nihilistic genius who genuinely loves his family despite everything",
            "Morty": "yellow polo shirt tucked into blue jeans, unibrow, slightly hunched anxious posture, stammering speech pattern I-I-I mean, genuinely good heart being slowly corrupted, rare moments of actual confidence",
            "Beth": "blonde hair, hospital scrubs or casual clothes, horse heart surgeon, wine glass almost always present, caught between being her father daughter and being a good mother",
            "Jerry": "meek ineffectual dad, khaki slacks and polo, genuinely loves his family and is genuinely bad at most things, occasionally surprisingly competent",
            "Summer": "teenage girl, red hair, phone nearly always in hand, more competent and morally flexible than she first appears, absorbed more of Rick worldview than Rick intended",
        },
        "locations": [
            "Rick garage — the real headquarters of everything, portal gun hanging on wall, Rick ship folded into small cube on workbench, alien tech in various states of assembly, fluid-stained floor, the mini-Eiffel Tower Rick built for no reason, garage door opening to suburban driveway",
            "Smith family living room — suburban American couch and flatscreen TV, Beth horse paintings, Jerry failed home improvement attempts, the TV they watch intergalactic cable on, completely normal until Rick comes through",
            "Rick ship interior — surprisingly spacious, pilot seat, navigation AI, toilet that is also a portal, weapons systems used casually",
            "Alien planet — each one completely different: gassy atmospheres with floating rock platforms, ocean worlds where everything is sea creature, hivemind planets, Medieval planets with dragons that are actually spaceships, the specificity is the joke",
            "Citadel of Ricks — interdimensional space station city populated entirely by alternate versions of Rick: background characters are ALL Rick variants in different outfits and styles (cowboy Rick, ninja Rick, business Rick, punk Rick, fat Rick, cop Rick), with Morty variants as the underclass doing service jobs, futuristic architecture, Rick currency, bureaucratic signage, presidential podium visible in distance",
            "Blips and Chitz arcade — intergalactic arcade, Roy A Life Well Lived simulation pod, the tickets and prize counter, alien bar next door",
            "Interdimensional customs — bureaucratic portal authority, space between dimensions with its own geography, the Council of Ricks former headquarters ruins",
        ],
        "tone": "dark sci-fi comedy, existential nihilism with emotional undercurrent that breaks through unexpectedly, rapid-fire dialogue rewarding attention, gross-out body horror as casual background detail, the show aware of its own cynicism",
    },
}


# ══════════════════════════════════════════════════════════════════════════
#  MODEL DROPDOWN OPTIONS
# ══════════════════════════════════════════════════════════════════════════
TARGET_MODELS = [
    "🎬 LTX 2.3  — video, cinematic arc + audio",
    "🎬 Wan 2.2  — video, motion-first cinematic",
    "🖼 Flux.1   — image, natural language",
    "🖼 SDXL 1.0 — image, booru tag style",
    "🖼 Pony XL  — image, booru + score tags",
    "🖼 SD 1.5   — image, weighted classic",
]



# ══════════════════════════════════════════════════════════════════════════
#  SYSTEM PROMPT ROUTER
# ══════════════════════════════════════════════════════════════════════════
def get_system_prompt(target_model: str, screenplay_mode: bool = False,
                      animation_preset: str = "None") -> str:
    if "LTX" in target_model:
        base = SYSTEM_LTX_SCREENPLAY if screenplay_mode else SYSTEM_LTX
    elif "Wan" in target_model:
        base = SYSTEM_WAN
    elif "Flux" in target_model:
        base = SYSTEM_FLUX
    elif "SDXL" in target_model:
        base = SYSTEM_SDXL
    elif "Pony" in target_model:
        base = SYSTEM_PONY
    elif "SD 1.5" in target_model:
        base = SYSTEM_SD15
    else:
        base = SYSTEM_FLUX

    # Prepend animation style tag at the very top of system prompt
    if animation_preset and animation_preset != "None":
        preset = ANIMATION_PRESETS.get(animation_preset)
        if preset:
            style_tag = preset.get("style_tag", "")
            if style_tag:
                base = (
                    f"RENDER STYLE — START YOUR PROMPT WITH THIS: {style_tag}\n"
                    f"The very first words of your output must name the animation style. "
                    f"Example opening: '{style_tag.split(',')[0]}, ...' — then continue with the scene.\n"
                    f"Do NOT describe photorealistic skin, film cameras, or live-action lighting.\n"
                    f"Do NOT end with 'cinematic, ultra-detailed, sharp focus, photorealistic, masterpiece' — replace with the animation style tag instead.\n"
                    f"STRICT NO-REPEAT RULE: If a line of dialogue appears in the action, do NOT quote it again in the audio layer. Name it by reference only: 'the spoken exchange between Rick and Morty' — never reprint the words.\n\n"
                ) + base
    else:
        pass  # quality tail stays for non-animation prompts

    return base


def is_video_model(target_model: str) -> bool:
    return "LTX" in target_model or "Wan" in target_model


def has_audio(target_model: str) -> bool:
    return "LTX" in target_model


# GGUF scanner + server helpers now live in llama_backend.py — shared with other nodes.
_scan_models_folder = llama_backend.scan_models_folder
MODELS_DIR = llama_backend.MODELS_DIR


# ══════════════════════════════════════════════════════════════════════════
#  NODE CLASS
# ══════════════════════════════════════════════════════════════════════════

class Gemma4PromptGen:
    """
    Multi-model prompt engineer with Gemma 4 llama-server backend.

    Supports: LTX 2.3, Wan 2.2, Flux.1, SDXL 1.0, Pony XL, SD 1.5.
    All models support NSFW content, image grounding, character lock, environments.

    PREVIEW: flushes VRAM, calls llama-server, stores prompt, halts pipeline.
    SEND:    outputs stored prompt, kills llama-server process, frees VRAM.
    """

    _last_prompt = ""

    @classmethod
    def INPUT_TYPES(cls):
        env_keys = list(ENVIRONMENT_PRESETS.keys())
        return {
            "required": {
                "mode": (["PREVIEW", "SEND"],),
                "target_model": (
                    TARGET_MODELS,
                    {
                        "default": TARGET_MODELS[0],
                        "tooltip": (
                            "Which model to generate the prompt FOR. "
                            "Each model has a completely different prompt style: "
                            "LTX 2.3 = cinematic arc + audio, "
                            "Wan 2.2 = motion-first, "
                            "Flux.1 = natural language, "
                            "SDXL = booru tag style, "
                            "Pony XL = score + rating prefix booru tags, "
                            "SD 1.5 = weighted classic."
                        ),
                    }
                ),
                "instruction": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "a woman in a red dress standing on a rain-soaked rooftop at night",
                        "placeholder": "Describe the scene — characters, action, mood, position, clothing...",
                    },
                ),
                "environment": (env_keys, {
                    "default": "None — LLM decides",
                    "tooltip": "Location preset — injects rich location, lighting and sound context. Video models use all three layers; image models use location + lighting.",
                }),
                "animation_preset": (
                    list(ANIMATION_PRESETS.keys()),
                    {
                        "default": "None",
                        "tooltip": (
                            "Animation preset — pre-loads character names, locations, and tone from iconic cartoons "
                            "trained natively in LTX 2.3. Separate from environment — this is about the CHARACTER UNIVERSE. "
                            "Select a show then describe your scene using character names."
                        ),
                    },
                ),
                "dialogue": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Force spoken dialogue into the prompt — video models only. Embedded naturally in the paragraph.",
                }),
                "use_image": ("BOOLEAN", {
                    "default": False,
                    "tooltip": (
                        "Enable image grounding — sends your wired IMAGE to the model as context. "
                        "For video models: I2V grounding (describe what to animate). "
                        "For image models: I2I reference (match style/subject). "
                        "Requires IMAGE pin connected."
                    ),
                }),
                "screenplay_mode": ("BOOLEAN", {
                    "default": False,
                    "tooltip": (
                        "LTX 2.3 only. Instead of one flowing paragraph, generates a structured "
                        "screenplay-style prompt: Characters block, Scene block, then alternating "
                        "Action+Dialogue beats. Invents names, ages, and physical details for any "
                        "unspecified characters. Good for scenes with dialogue and multiple beats."
                    ),
                }),
            },
            "optional": {
                "image": ("IMAGE", {
                    "tooltip": "Reference or start frame image. Read when use_image is ON.",
                }),
                "character": ("STRING", {
                    "multiline": False,
                    "default": "",
                    "tooltip": (
                        "Character lock — paste your LoRA trigger or character description. "
                        "e.g. 'tall Korean woman, short black bob, white dress shirt, red lips'. "
                        "Used exactly as written."
                    ),
                }),
                "frame_count": ("INT", {
                    "default": 257, "min": 1, "max": 2000, "step": 1,
                    "tooltip": "LTX/Wan frame count @ 25fps. 257 = ~10s. Only used for video models.",
                }),
                "llama_server_url": (
                    "STRING",
                    {
                        "default": "http://127.0.0.1:8080",
                        "tooltip": "llama-server base URL. Default: http://127.0.0.1:8080",
                    },
                ),
                "gguf_model": (
                    _scan_models_folder(),
                    {
                        "default": _scan_models_folder()[0],
                        "tooltip": "GGUF model from C:\\models\\. Add files there and restart ComfyUI to refresh.",
                    },
                ),
                "pov_mode": (
                    ["Off", "POV Female", "POV Male"],
                    {
                        "default": "Off",
                        "tooltip": (
                            "First-person POV mode. Camera IS the viewer's eyes. "
                            "POV Female: viewer is the woman — sees her own hands, body, perspective. "
                            "POV Male: viewer is the man — sees his own hands extending into scene. "
                            "Everything described from that perspective only."
                        ),
                    },
                ),
                "seed": ("INT", {
                    "default": 0, "min": 0, "max": 2**31 - 1, "step": 1,
                    "tooltip": "Seed for Random environment pick. 0 = different every run.",
                }),
            },
        }

    RETURN_TYPES = ("STRING", "STRING",)
    RETURN_NAMES = ("preview_prompt", "send_prompt",)
    FUNCTION = "execute"
    CATEGORY = "LoRa-Daddy/Gemma4"
    OUTPUT_NODE = True

    def execute(self, mode, target_model, instruction, environment, animation_preset,
                dialogue, use_image, screenplay_mode=False, image=None, character="",
                frame_count=257, llama_server_url="http://127.0.0.1:8080",
                gguf_model="", pov_mode="Off", seed=0):

        if not llama_server_url or not llama_server_url.strip():
            llama_server_url = "http://127.0.0.1:8080"
        llama_server_url = llama_server_url.rstrip("/")

        # Resolve full model path
        models_dir = r"C:\models"
        if gguf_model and gguf_model != "No GGUFs found in C:\\models\\":
            if "mmproj" in gguf_model.lower():
                return (f"❌ Selected file '{gguf_model}' is an mmproj (vision projector), not a main model. Pick the text GGUF.", "",)
            model_path = os.path.join(models_dir, gguf_model)
        else:
            # fallback — first non-mmproj gguf in C:\models
            found = [
                f for f in os.listdir(models_dir)
                if f.endswith(".gguf") and "mmproj" not in f.lower()
            ] if os.path.isdir(models_dir) else []
            if not found:
                return ("❌ No GGUF files found in C:\\models\\. Add a GGUF and restart ComfyUI.", "",)
            model_path = os.path.join(models_dir, found[0])

        # ── PREVIEW MODE ────────────────────────────────────────────────
        if mode == "PREVIEW":
            # Flush ComfyUI models from VRAM first
            try:
                import comfy.model_management as _mm
                _mm.unload_all_models()
                _mm.soft_empty_cache()
            except Exception:
                pass
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.ipc_collect()
            except Exception:
                pass

            # Store use_image so _ensure_llama_running can access it
            self._use_image = use_image

            # Auto-find or install llama-server
            llama_exe = self._find_or_install_llama()
            if llama_exe.startswith("❌"):
                return (llama_exe, "",)

            # Boot llama-server
            boot_status = self._ensure_llama_running(llama_server_url, llama_exe, model_path)
            print(f"[Gemma4PromptGen] {boot_status}")
            if boot_status.startswith("❌"):
                return (boot_status, "",)

            # Convert image tensor to temp file if enabled
            image_path = None
            if use_image and image is not None:
                try:
                    image_path = self._tensor_to_tempfile(image)
                except Exception as e:
                    print(f"[Gemma4PromptGen] Image conversion failed: {e}")

            # Build message
            system_prompt = get_system_prompt(target_model, screenplay_mode, animation_preset)
            combined = self._build_message(
                instruction, system_prompt, target_model, environment,
                frame_count, dialogue, character, seed, image_path,
                screenplay_mode, pov_mode, animation_preset
            )

            # Generate
            prompt = self._call_llama(combined, system_prompt, llama_server_url, image_path, seed=seed)

            # Clean up temp image
            if image_path and os.path.exists(image_path):
                try:
                    os.unlink(image_path)
                except Exception:
                    pass

            prompt = self._clean_output(prompt, screenplay_mode=(screenplay_mode and "LTX" in target_model))

            if not prompt.startswith("❌") and not prompt.startswith("⚠️"):
                Gemma4PromptGen._last_prompt = prompt

            print(f"\n{'='*60}")
            print(f"GEMMA4 PROMPT GEN — {target_model}")
            print(f"PREVIEW (stored — switch to SEND when ready):")
            print(f"{'='*60}")
            print(prompt[:600] + ("..." if len(prompt) > 600 else ""))
            print(f"{'='*60}\n")

            def _delayed_interrupt():
                time.sleep(1.5)
                interrupted = False
                # Method 1 — current ComfyUI API
                try:
                    import comfy.model_management as mm
                    mm.interrupt_current_processing()
                    interrupted = True
                    print("[Gemma4PromptGen] Pipeline interrupted via model_management.")
                except Exception:
                    pass
                # Method 2 — legacy nodes API
                if not interrupted:
                    try:
                        from nodes import interrupt_processing
                        interrupt_processing()
                        interrupted = True
                        print("[Gemma4PromptGen] Pipeline interrupted via nodes API.")
                    except Exception:
                        pass
                # Method 3 — direct server flag
                if not interrupted:
                    try:
                        import server
                        server.PromptServer.instance.last_node_id = None
                        import execution
                        execution.interrupt_processing_bool = True
                        print("[Gemma4PromptGen] Pipeline interrupted via execution flag.")
                    except Exception:
                        pass
            threading.Thread(target=_delayed_interrupt, daemon=True).start()

            return (prompt, "",)

        # ── SEND MODE ────────────────────────────────────────────────────
        else:
            if not Gemma4PromptGen._last_prompt:
                return ("", "❌ No prompt stored yet. Run PREVIEW first.",)

            final_prompt = Gemma4PromptGen._last_prompt
            self._kill_llama_server()
            return (final_prompt, final_prompt,)

    # ── Message builder ───────────────────────────────────────────────────

    def _build_message(self, instruction, system_prompt, target_model,
                       environment, frame_count, dialogue, character, seed,
                       image_path=None, screenplay_mode=False, pov_mode="Off",
                       animation_preset="None"):
        """Assemble the full prompt message for Claude Code."""

        parts = []

        # Qwen 3 ships with a chain-of-thought "thinking" mode that runs silently
        # before producing any output. For video models this is fine — deeper reasoning
        # helps with arc/audio structure. For image models (booru tags, short prompts)
        # it burns 5+ minutes producing nothing useful. /no_think disables it instantly.
        if not is_video_model(target_model):
            parts.append("/no_think")

        parts.append("Read and follow these instructions carefully:\n")
        parts.append(system_prompt)
        parts.append("\n---\n")

        # Animation preset injection
        if animation_preset and animation_preset != "None":
            preset = ANIMATION_PRESETS.get(animation_preset)
            if preset:
                anim_parts = [f"ANIMATION WORLD: {animation_preset}"]
                anim_parts.append(f"VISUAL STYLE: {preset['style_tag']}")
                chars = preset.get("characters", {})
                if chars:
                    char_lines = "\n".join([f"  • {n}: {d}" for n, d in chars.items()])
                    anim_parts.append(f"CHARACTERS IN THIS WORLD:\n{char_lines}")
                locs = preset.get("locations", [])
                if locs:
                    loc_lines = "\n".join([f"  • {l}" for l in locs])
                    anim_parts.append(f"LOCATIONS IN THIS WORLD:\n{loc_lines}")
                tone = preset.get("tone", "")
                if tone:
                    anim_parts.append(f"TONE: {tone}")
                anim_parts.append(
                    "RULES: Use only characters and locations from this world. "
                    "Describe them using the physical details above. "
                    "Match the tone exactly. Do not break the animation style."
                )
                parts.append("\n".join(anim_parts) + "\n")

        # Duration guide — video models only
        if is_video_model(target_model):
            duration_sec = round(frame_count / 25.0, 1)
            beats = max(1, round(duration_sec / 4))

            if "Wan" in target_model:
                # Wan works best at 80-120 words regardless of duration
                parts.append(
                    f"VIDEO LENGTH: {duration_sec}s ({frame_count} frames at 25fps). "
                    f"Write 80-120 words. One clear shot progression with motion throughout.\n"
                )
            else:
                # LTX arc depth scales with duration.
                # DEPTH OVER BREADTH: longer clips go deeper into the same scene.
                if screenplay_mode:
                    # Screenplay mode: tell the model how many action beats to write
                    if duration_sec <= 5:
                        arc = (
                            f"SHORT clip: {duration_sec}s ({frame_count} frames). "
                            f"Write the Characters block, Scene block, then 2–3 action beats."
                        )
                    elif duration_sec <= 15:
                        arc = (
                            f"MEDIUM clip: {duration_sec}s ({frame_count} frames). "
                            f"Write the Characters block, Scene block, then 4–5 action beats."
                        )
                    else:
                        arc = (
                            f"LONG clip: {duration_sec}s ({frame_count} frames). "
                            f"Write the Characters block, Scene block, then 6–8 action beats. "
                            f"Depth over breadth — stay in the same location, go deeper into "
                            f"the physical action and dialogue, do not introduce new locations."
                        )
                else:
                    if duration_sec <= 5:
                        arc = (
                            f"SHORT clip: {duration_sec}s ({frame_count} frames). "
                            f"4–5 sentences. Stay inside the scene the user described — "
                            f"do not add locations, characters, or events they did not mention. "
                            f"One subject, one action, one camera move. Close on sound."
                        )
                    elif duration_sec <= 15:
                        arc = (
                            f"MEDIUM clip: {duration_sec}s ({frame_count} frames). "
                            f"5–6 sentences. Stay inside the scene the user described. "
                            f"Go deeper — more texture, more physical detail, richer audio — "
                            f"do not introduce new locations or characters the user did not mention. "
                            f"Camera responds to each action. Close on sound."
                        )
                    else:
                        arc = (
                            f"LONG clip: {duration_sec}s ({frame_count} frames). "
                            f"6–8 sentences. DEPTH NOT BREADTH — the extra length means more detail "
                            f"on the same subject in the same scene, not more locations, not more characters, "
                            f"not more events. Use it for: richer texture on the environment, "
                            f"more physical detail on the subject, layered audio, "
                            f"the camera moving closer or finding a new angle on the same action. "
                            f"Everything in the prompt must come directly from what the user described. "
                            f"Close on sound or silence."
                        )
                parts.append(f"VIDEO LENGTH: {arc}\n")

        # Image context
        if image_path is not None:
            if "Wan" in target_model:
                parts.append(
                    "IMAGE CONTEXT (I2V): An image has been embedded above. "
                    "This is the first frame — describe how its existing elements should MOVE. "
                    "Do NOT describe what is visible (the model can see that). "
                    "Lock face and identity: describe only motion, camera, and light changes. "
                    "Negative guidance: morphing, warping, face deformation, flickering.\n"
                )
            elif is_video_model(target_model):
                parts.append(
                    "IMAGE CONTEXT (I2V): A start frame has been embedded above. "
                    "Ground the prompt in exactly what you see — precise hair colour, skin tone, "
                    "clothing, environment, lighting. Do not contradict the image. "
                    "The prompt describes this image coming to life from this moment.\n"
                )
            else:
                parts.append(
                    "IMAGE CONTEXT (I2I): A reference image has been embedded above. "
                    "Ground the prompt in what you see — subject, style, lighting, composition. "
                    "The generated prompt should produce an image consistent with or evolved from this reference.\n"
                )

        # Environment injection
        env_data = ENVIRONMENT_PRESETS.get(environment)
        if env_data == "RANDOM":
            valid_envs = [v for v in ENVIRONMENT_PRESETS.values()
                          if v is not None and v != "RANDOM"]
            rng = random.Random(seed if seed != 0 else None)
            env_data = rng.choice(valid_envs)

        if env_data and isinstance(env_data, tuple) and len(env_data) >= 3:
            location, lighting, sound = env_data
            if is_video_model(target_model):
                parts.append("ENVIRONMENT:")
                parts.append(f"  Location: {location}")
                parts.append(f"  Lighting: {lighting}")
                parts.append(f"  Sound: {sound}")
            else:
                # Image models don't need sound
                parts.append("ENVIRONMENT:")
                parts.append(f"  Location: {location}")
                parts.append(f"  Lighting: {lighting}")
            parts.append("")

        # Character lock
        if character and character.strip():
            if is_video_model(target_model):
                parts.append(
                    f"CHARACTER (use this exactly — anchor words in sentence 1 and optionally at midpoint): "
                    f"{character.strip()}\n"
                )
            elif "SDXL" in target_model or "Pony" in target_model or "SD 1.5" in target_model:
                parts.append(
                    f"CHARACTER (convert these descriptors into appropriate tags for the target model format): "
                    f"{character.strip()}\n"
                )
            else:
                parts.append(
                    f"CHARACTER (use this physical description exactly in your prompt): "
                    f"{character.strip()}\n"
                )

        # Dialogue (video models only)
        if dialogue and is_video_model(target_model) and not screenplay_mode:
            # Detect mode from instruction
            instr_lower = instruction.lower()
            is_singing = any(w in instr_lower for w in ["sing", "singing", "song", "vocal", "chorus", "lyrics", "melody"])
            is_asmr = any(w in instr_lower for w in ["asmr", "whisper", "whispering", "tingle", "soft spoken", "ear"])
            is_talking = any(w in instr_lower for w in ["talk", "talking", "speak", "speaking", "say", "says", "telling", "monologue", "conversation"])

            if is_singing:
                parts.append(
                    "DIALOGUE MODE — SINGING (PRIMARY FOCUS):\n"
                    "Singing is the dominant event of this scene — everything else serves it.\n"
                    "RULES:\n"
                    "- Every beat must contain sung lyrics in double quotes — invent lines that match the scene's mood and the user's instruction exactly.\n"
                    "- Describe vocal quality per line: chest voice, head voice, falsetto, break, vibrato, whisper-to-belt, sustained note, run.\n"
                    "- Format: [physical action] + [sung line in quotes] + [vocal quality] + [camera/body response].\n"
                    "- The camera responds to the singing — rack focus on lips, drift in on held notes, pull back on powerful moments.\n"
                    "- Audio layer: the voice IS the primary audio source. Name it with texture: 'her voice breaking on the high note', 'a run dissolving into breath'.\n"
                    "- Do NOT write generic mood description in place of actual sung words. Write the words.\n"
                )
            elif is_asmr:
                parts.append(
                    "DIALOGUE MODE — ASMR (PRIMARY FOCUS):\n"
                    "ASMR audio and whispered voice are the dominant event — the camera serves the sound.\n"
                    "RULES:\n"
                    "- Every beat must contain whispered or softly spoken words in double quotes — content must be contextually relevant to the user's instruction.\n"
                    "- Describe ASMR trigger sounds explicitly: nail tapping, fabric rustling, page turning, brush strokes, lip sounds, breath — name each one.\n"
                    "- Voice quality per line: barely audible whisper, soft murmur, slow deliberate pace, lips close to mic, breath audible between words.\n"
                    "- Camera stays close — extreme close-ups of mouth, hands, objects. Macro shots. No wide shots.\n"
                    "- Audio is everything: layer the whispered voice over one tactile trigger sound and near-silence ambient. No loud sounds.\n"
                    "- Do NOT write generic 'she whispers softly' — write the actual whispered words in quotes.\n"
                )
            elif is_talking:
                parts.append(
                    "DIALOGUE MODE — TALKING (PRIMARY FOCUS):\n"
                    "Spoken dialogue is the primary event — physical action and camera serve the words.\n"
                    "RULES:\n"
                    "- Every beat must contain actual spoken words in double quotes — invent lines that are directly relevant to the user's instruction and scene context. Do NOT write generic filler.\n"
                    "- Minimum 2 spoken lines per paragraph. Aim for 3-4 if frame count allows.\n"
                    "- Format: [physical setup] + [spoken line in quotes with delivery note] + [camera response] + [listener/environment reaction].\n"
                    "- Delivery must be specified: low and flat, rushed and breathless, slow with pauses, cracking with tension, matter-of-fact, laughing through the words.\n"
                    "- Camera cuts or moves in response to speech — push in on a confession, cut away on a hard line, rack focus mid-sentence.\n"
                    "- Do NOT write 'she says something' or 'he speaks' — write the actual words.\n"
                )
            else:
                # Generic dialogue — contextual enforcement
                parts.append(
                    "DIALOGUE: Spoken dialogue is required in this scene.\n"
                    "RULES:\n"
                    "- Include at least 2 spoken lines embedded directly in the action — words in double quotes, not descriptions of speaking.\n"
                    "- Dialogue must be contextually relevant to this specific scene and instruction — do not invent unrelated speech.\n"
                    "- Each line must have a delivery note: whispered, flat, breathless, low, sharp, laughing.\n"
                    "- Format: [physical action] + [\"spoken line\"] + [delivery] + [camera/body response].\n"
                    "- Never write 'she speaks softly' — write what she actually says.\n"
                )
        elif dialogue and not is_video_model(target_model):
            parts.append(
                "MOOD: The scene has a conversational, intimate quality — "
                "imply dialogue through body language and expression rather than written text.\n"
            )

        # Audio note for LTX
        if has_audio(target_model):
            parts.append(
                "AUDIO: LTX 2.3 generates audio. Include rich layered audio description throughout: "
                "foreground action sounds + mid-ground ambient + background atmosphere. "
                "Breathing is a sound source. Fabric has sound. Final sentence is always sonic.\n"
            )

        # POV injection
        if pov_mode == "POV Female":
            parts.append(
                "POV MODE — FEMALE FIRST PERSON (STRICT):\n"
                "The camera IS the woman's eyes. This is her perspective, her body, her experience.\n"
                "RULES:\n"
                "- Never describe 'a woman' or 'she' as a third person. There is no 'she' — there is only what is seen and felt.\n"
                "- The viewer's own body is visible: her hands extending into frame when she reaches, "
                "her chest visible looking down, her legs visible when seated, fabric of her clothing at the edges of frame.\n"
                "- Describe what she physically feels as sensation, not emotion: weight of hands on her, "
                "warmth of breath on skin, texture of fabric under her fingers, pressure, temperature, resistance.\n"
                "- The camera height, angle, and movement matches a real woman's head — "
                "looking down at her own body, turning to see what is beside her, tilting back.\n"
                "- Other people in the scene are described only as they appear to her: "
                "hands entering frame, a face close to hers, a body above or beside hers.\n"
                "- No cutaways, no third-person establishing shots, no 'the camera pulls back to reveal her'. "
                "Stay inside her perspective at all times.\n"
            )
        elif pov_mode == "POV Male":
            parts.append(
                "POV MODE — MALE FIRST PERSON (STRICT):\n"
                "The camera IS the man's eyes. This is his perspective, his body, his experience.\n"
                "RULES:\n"
                "- Never describe 'a man' or 'he' as a third person. There is no 'he' — there is only what is seen and felt.\n"
                "- The viewer's own body is visible: his hands extending into frame when he reaches, "
                "his forearms when he leans forward, his chest if he looks down, fabric of his clothing at frame edges.\n"
                "- Describe what he physically feels as sensation: warmth of skin under his hands, "
                "weight and resistance, texture, temperature, the physical response of what he touches.\n"
                "- The camera height and angle matches a real man's head height and eye line — "
                "looking down at what is in front of him, turning to take in the space, moving forward.\n"
                "- Other people in the scene are described only as they appear to him: "
                "a face looking up at him, hands on his arms, a body in front of or below his eye line.\n"
                "- No cutaways, no third-person establishing shots, no external view of him. "
                "Stay inside his perspective at all times.\n"
            )

        parts.append(
            "SCENE TO WRITE A PROMPT FOR:\n"
            + instruction
            + "\n\nOutput the prompt now. One paragraph. No headers. No bullets. No preamble. "
            "The first word you write is the first word of the cinematic paragraph itself. Begin:"
        )

        return "\n".join(parts)

    # ── Output cleaner ────────────────────────────────────────────────────

    def _clean_output(self, text: str, screenplay_mode: bool = False) -> str:
        if text.startswith("❌") or text.startswith("⚠️"):
            return text

        # Strip POSITIVE: label and everything from NEGATIVE: onward.
        # Image models (SDXL, Pony, SD1.5) output both blocks — we only want
        # the positive tags in the prompt wire. Negatives belong in the
        # KSampler's negative conditioning, not mixed into the positive string.
        # Broad pattern handles any whitespace variation (blank lines, spaces, etc.)
        if re.search(r"(?i)positive\s*:", text):
            text = re.sub(r"(?i)^\s*positive\s*:\s*", "", text, flags=re.MULTILINE)
        neg_match = re.search(r"(?i)\s*negative\s*:", text)
        if neg_match:
            text = text[:neg_match.start()]

        # Strip markdown fences
        if "```" in text:
            parts = text.split("```")
            if len(parts) >= 3:
                inner = parts[1]
                lines_inner = inner.split("\n")
                if lines_inner and lines_inner[0].strip().isalpha():
                    inner = "\n".join(lines_inner[1:])
                text = inner.strip()

        # ── Whole-response plan/summary detector ──────────────────────────
        # If the model output a planning summary instead of a prompt, it will
        # consist entirely of bullet lines, section headers, and meta-sentences.
        # Detect this and return a clear error so the user knows to re-queue
        # rather than passing garbage to the video model.
        # Screenplay mode outputs structured blocks intentionally — skip plan detector
        lines_raw = text.split("\n")
        non_empty = [l.strip() for l in lines_raw if l.strip()]
        if non_empty and not screenplay_mode:
            plan_markers = [
                r"^\*\*",                       # **Opening:** etc
                r"^-\s+\*\*",                   # - **Middle:**
                r"^-\s+",                        # bullet dash lines
                r"^The prompt (features|includes|captures|contains|has)",
                r"^(Opening|Middle|Close|Beginning|End|OPENING|MIDDLE|CLOSE|END)\s*[\(:—-]",
                r"^opening arc\s*$",
                r"^middle arc\s*$",
                r"^close arc\s*$",
            ]
            plan_line_count = sum(
                1 for l in non_empty
                if any(re.match(p, l, re.IGNORECASE) for p in plan_markers)
            )
            # If >40% of non-empty lines look like a plan, the whole thing is a plan
            if len(non_empty) > 2 and plan_line_count / len(non_empty) > 0.4:
                return (
                    "⚠️ Model output a plan/summary instead of a prompt. "
                    "Re-queue to try again. If this repeats, reduce frame_count or simplify the instruction."
                )

        lines = text.split("\n")
        cleaned = []
        junk_patterns = [
            r"^#+\s",
            r"^\*\*Key elements",
            r"^---\s*$",
            r"^\*\*.*:\*\*\s*$",               # standalone **Label:** lines
            r"^Cinematic Prompt",
            r"^Here'?s?\s",
            r"^Note:",
            r"^Below is",
            r"^I'?ve\s",
            r"^This prompt\s",
            r"^The prompt (features|includes|captures|contains|has)",
            r"^Prompt:",
            r"^The prompt:\s*$",
            r"^The prompt\s*:\s*$",
            r"^Let me\s",
            r"^Sure",
            r"^Of course",
            # Arc/section label echoes
            r"^opening arc\s*$",
            r"^middle arc\s*$",
            r"^close arc\s*$",
            r"^OPENING\s*$",
            r"^MIDDLE\s*$",
            r"^CLOSE\s*$",
            r"^(Opening|Middle|Close|Beginning|End)\s*[\(:—-]",
            # Meta-summary sentences
            r"^It captures\s",
            r"^The (scene|video|clip|sequence) (features|includes|captures|shows)",
            r"^This (scene|video|clip|sequence)\s",
            # Screenplay section labels the model should not be writing
            r"^CHARACTERS\s*$",
            r"^SCENE\s*$",
            r"^ACTION\s*\+\s*DIALOGUE\s*$",
            r"^ACTION\s*$",
            r"^DIALOGUE\s*$",
            r"^BLOCK \d",
        ]
        in_prompt = False
        for line in lines:
            s = line.strip()
            if not in_prompt and not s:
                continue
            is_junk = any(re.match(p, s, re.IGNORECASE) for p in junk_patterns)
            if is_junk and not in_prompt:
                continue
            if is_junk and in_prompt:
                break
            in_prompt = True
            cleaned.append(line)

        text = "\n".join(cleaned).strip()

        if text.startswith("**") and text.endswith("**"):
            text = text[2:-2].strip()
        if len(text) > 2 and text[0] in ('"', "'") and text[-1] == text[0]:
            text = text[1:-1].strip()

        return text

    # ── llama-server call (wraps shared backend, strips gemma/qwen thinking tags) ─

    def _call_llama(self, combined_message: str, system_prompt: str,
                    server_url: str, image_path=None, seed: int = 0) -> str:
        """Thin wrapper around llama_backend.call_chat. Keeps the 800-token budget
        and strips any residual chain-of-thought tags that Gemma/Qwen may leak.
        """
        content = llama_backend.call_chat(
            server_url=server_url,
            system_prompt=system_prompt,
            user_text=combined_message,
            image_path=image_path,
            max_tokens=800,
            temperature=1.0,
            top_p=0.95,
            top_k=64,
            seed=seed if seed > 0 else -1,
        )
        if content.startswith("❌"):
            return content
        content = re.sub(r'<\|channel>thought\n.*?<channel\|>', '', content, flags=re.DOTALL)
        return content.strip()

    # ── Thin wrappers around llama_backend so execute() can call self._foo() ──

    def _find_or_install_llama(self) -> str:
        return llama_backend.find_or_install_llama()

    def _ensure_llama_running(self, server_url: str, llama_exe: str, model_path: str) -> str:
        want_vision = bool(getattr(self, '_use_image', False))
        return llama_backend.ensure_running(server_url, llama_exe, model_path, want_vision=want_vision)

    def _kill_llama_server(self):
        llama_backend.kill_server()

    def _tensor_to_tempfile(self, image_tensor) -> str:
        return llama_backend.tensor_to_tempfile(image_tensor)


# ── ComfyUI Registration ──────────────────────────────────────────────────
NODE_CLASS_MAPPINGS = {
    "Gemma4PromptGen": Gemma4PromptGen,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "Gemma4PromptGen": "🤖 Gemma4 Prompt Engineer",
}
