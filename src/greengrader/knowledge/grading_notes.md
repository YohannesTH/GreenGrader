# Notes shipped with the grader

These notes are the retrieval corpus. They are a short reading of the October 2010 ECX coffee contracts (a public PDF copy is at https://www.solino-coffee.com/media/kaffeeboerse-aethiopien.pdf) plus the limits of this photo tool. They are not a cupping manual and not a current ECTA circular.

## What a photo cannot grade

Moisture, screen size, odor, color points, shape-and-make points, cup cleanness, acidity, body, and flavor are not measurements this program makes. The October 2010 contracts cap moisture at 11.5% by weight and require at least 85% by weight to remain on screen 14. A picture does not show either number. Do not call a photo result an official ECX or ECTA grade.

## Primary and secondary defects in the 2010 list

Primary defects in that document are full black, full sour, fungus attacked, foreign matter, and insect damaged. Secondary defects include partial black, partial sour, floater, immature, withered, shell, slightly insect damaged, foxy, under dried, over dried, mixed dried, stinkers, faded, coated, light, and starved. This model's four labels cannot split full insect damage from slight insect damage, or full black from partial black.

## Washed commercial defect points

For washed commercial coffee the October 2010 raw-value table gives primary-defect points by count: 0 counts as 10, 1-4 as 8, 5-6 as 6, 7-10 as 4, 11-15 as 2, and more than 15 as 1. Secondary defect is by weight share: under 5% is 10, under 8% is 8, under 10% is 6, under 12% is 4, under 14% is 2, and above 14% is 1. Those two columns are only part of raw value. Total grade also uses shape, color, odor, and cup quality. The same document's washed grade bands run from grade 1 at 91-100 total points down to grade 9 at 20-30.

## Unwashed commercial defect points

For unwashed commercial coffee the primary-count column is under 5 counts as 15, 6-10 as 12, 11-15 as 9, 16-20 as 6, 21-25 as 3, and more than 25 as 1.5. The printed table does not name a count of exactly 5. Secondary weight share is under 5% as 15, under 10% as 12, under 15% as 9, under 20% as 6, under 25% as 3, and above 25% as 1.5. This page does not state the mass of the sample those counts were taken from.

## Bean-level intervals are not lot intervals

A Wilson interval on beans inside one photo assumes each bean is an independent trial and each label is correct. Beans that shared a tray, a scoop, and a light are one cluster. With one photo, between-photo variance is not identifiable, so a cluster bootstrap cannot produce a lot-level range. Classification mistakes are outside both intervals.

## UNICAMP images and synthetic paint

The single-bean photographs, when present, come from the UNICAMP dataset DOI 10.25824/redu/8BNEOD. The Dataverse record used for this project states CC BY-NC 4.0. Painted ellipses from the synthetic generator are not coffee and must stay out of that split. Peaberry in the UNICAMP labels is mapped to the normal class for the four-class model and the source name is kept. Immature, sour, shell, and shell-center beans are out of the four-class scope.
