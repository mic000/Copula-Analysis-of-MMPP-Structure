# Bellcore BC-pAug89

The Internet Traffic Archive distributes the Ethernet packet-timestamp trace
captured by Will Leland and Dan Wilson. The source trace is freely redistributable.

- Archive description: https://ita.ee.lbl.gov/html/contrib/BC.html
- Original data: https://ita.ee.lbl.gov/traces/BC-pAug89.TL.Z
- Measurement reference: Leland and Wilson, *High time-resolution measurement
  and analysis of LAN traffic*, IEEE INFOCOM, 1991.

The CSV has one count per second. For each timestamp in the first archive column,
we increment the bin indexed by its integer part. The final partial second is
omitted, leaving 3,142 complete bins. The second archive column (packet size)
does not enter the packet count.
