# The scope of a location claim changes what the robot can leave unread

The original 169 jobs start with a named object previously seen on a supported surface. Ask where to look on a later HSR visit. A search through the publisher's intended, above-floor object annotations found 117. Its other 52 answers were open under this precise search contract. The manufacturer of the dataset explicitly notes that objects on the floor are sometimes captured incidentally in the same surface reconstructions and flags those records. We tested whether those same 52 answers stay open when the work order instead asks about evidence anywhere in the available reconstruction.

| Current qualified name evidence | Old-name jobs | Can answer existence in the broader reconstruction? |
| --- | ---: | --- |
| Among intended support objects only | 117 | Yes |
| Incidental floor group only | 8 | Yes |
| Both types | 0 | Yes |
| Neither | 44 | Open |

Changing the scope of the predicate resolved **8 of 52** names previously unresolved. Seven belonged to BigRoom and one to LivingArea. None of the other 117 jobs obtained an earlier name from this added channel. In two floor-only cases the medians for the same name in separate reconstructions differed by more than 5 cm. The floor readings therefore established existence for eight additional names and supplied a unique position under that tolerance for six. Duplicate or inconsistent reconstructions can account for the other two. The data do not identify a unique real path taken by an object between visits.

For example, on BigRoom visit 5, the chips-can name still had an above-floor record. In visit 6 no inspected surface had an intended above-floor record for it. The **first** reconstructed surface in the registered search order already contained 1,383 finite native points labeled with that same name and flagged as a floor object. A robot that accepts only table evidence must leave this table-location order open. The same acquired bundle can support a broader positive existence report. A point-wise reference annotation is used by the replay observer. It does not measure automatic visual recognition performance.

The 169 original jobs, source ordering and 32-point eligibility threshold were frozen in advance of examining the floor results. An independent reader rebuilt the eligible old names, decoded binary XYZ with Python struct, and checked all 169 classifications against the saved outputs. Raw point data stay at the provider. The existing input for this script is the full ObChange archive plus the earlier registered source-replay products, which the public ObChange workflow can regenerate.

    python3 evaluate.py /path/to/ObChange.zip
    python3 audit.py /path/to/ObChange.zip

Source point clouds and annotations were published by Edith Langer (2022), [TU Wien ObChange Dataset](https://doi.org/10.48436/y3ggy-hxp10), under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). All conclusions apply to the observed reconstructions. The 44 remaining names carry no judgment of physical disappearance.
