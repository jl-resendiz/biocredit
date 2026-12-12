# The market that forgot most of the ecosystems it was built to protect

*Australia's largest biodiversity offset scheme trades in 252 types of ecosystem. Only 45 of them have anything like a working market. Here is why, and what would help.*

---

Biodiversity offsets rest on a simple promise. If a developer clears a patch of woodland, they pay someone else to protect or restore an equivalent patch of woodland somewhere else. Nature loses here and gains there, and on paper the books balance.

The idea has spread. Mandatory offset schemes now move an estimated $11.7 billion a year, and at least nineteen national and subnational schemes are running or being built across six continents. England made Biodiversity Net Gain mandatory in 2024. Most of these schemes work the same way: the regulator divides nature into ecosystem types, and a developer who damages one type has to buy credits for that same type.

So that is the promise. I wanted to know whether it holds, one ecosystem at a time.

## Looking at the receipts

New South Wales runs Australia's largest mandatory offset market, the Biodiversity Offsets Scheme. It turns over about AUD 105 million a year, and, unusually, it publishes its transaction register. I took the 1,124 priced transactions recorded between November 2019 and March 2026 and matched them against the register of credit supply.

The scheme recognises **252 ecosystem credit types**, each one a distinct vegetation community. Every one of them has landholders registered to supply credits. So the supply is there, at least on paper.

Here is what actually traded:

- **112 types (44%) have never been traded.** Not once in six years.
- **Only 45 types (18%) have traded five or more times.** I use five transactions as a deliberately low bar for a "functional market", the point where a buyer can reasonably expect to find a seller and a price.
- **The gap isn't closing.** Below that threshold, transaction counts stay near zero across the whole period. No credit type shows a meaningful trend toward becoming viable.

You might expect the scheme to at least look after the communities it lists as threatened. Seventy-nine of the 252 types are listed Threatened Ecological Communities. They do much better than unlisted types, because development approvals name them explicitly. Under strict name matching, none of the 173 unlisted types shows up in the priced-transfer register at all.

But even the threatened communities are mostly left out. **47% of them (37 of 79) receive no direct market investment.** Thirty-one have never traded, and six have been bought only by a government agency using public fund money. Just 18 sustain a functional market. For more than three in four of the threatened communities the scheme exists to protect, it does not reliably deliver compensation.

## Where does the demand go?

The demand does exist. It just doesn't reach the market. Three mechanisms work together to send it elsewhere.

**1. Buyers pick the cheapest option.** A developer has an obligation to meet. When the rules let them satisfy it with a related ecosystem type in the same broad vegetation formation, they choose the cheapest one. That is rational, and it piles demand onto a handful of cheap, well-supplied types.

**2. When buyers can't find credits, they pay into a fund.** NSW lets developers pay money into the Biodiversity Conservation Fund instead of buying credits. The obligation then passes to a government agency, the Biodiversity Conservation Trust, which is supposed to buy the right credits for them. Thirty-five percent of all credit retirements go this way. Every obligation that goes into the fund is one less direct deal between a developer and a landholder, and it is the rare types, the ones with the thinnest supply, that most often end up in the fund.

**3. Popularity feeds on itself.** Credit types with ten or more past transactions are about **8.4 times more likely** to be chosen than types that have never traded. Liquidity attracts liquidity. Types that start out neglected stay neglected.

The fund is meant to be the safety net. For 24 credit types, the Trust is the only buyer that has ever turned up. It also pays much more: in thin markets, a median of AUD 5,989 per credit, against AUD 1,125 for ordinary compliance buyers, a 5.3-fold gap.

The net is stretched, though. Between 2022–23 and 2024–25 the Trust's share of credits more than doubled, from 7% to 16%. Over the same period, the share of its purchases that matched the specific ecosystem type behind the developer's obligation fell from **90% to 65%**. Picture a developer who damages Coastal Upland Swamp and pays into the fund expecting the swamp to be compensated. The Trust may end up buying a more readily available type, and the swamp gets nothing.

## Testing fixes before trying them

The transaction data show *what* is happening. To learn *why*, and which fixes might work, I built an agent-based model of the scheme. It includes the 252 real credit types, grouped into 15 vegetation formations across 40 bioregions, and four kinds of participant: cost-minimising developers, profit-seeking intermediaries, the government Trust, and the habitat banks that supply credits.

Nearly every parameter comes straight from the NSW registers. Only one is tuned, to match the observed fund-routing rate. The model then reproduces things it was never fitted to: overall functional coverage (16.3% simulated against 17.9% observed), the ranking of formations by trading volume (Spearman ρ = 0.98), and the five formations that are close to market-extinct in reality (grasslands, rainforests, saline wetlands, arid shrublands and heathlands).

Then I tested five policy changes:

| Intervention | Functional coverage | Share routed via fund |
|---|---|---|
| **Restrict fund pay-in** ("bypass reduction") | **17.5%** | 21.3% |
| **Redirect 20% of demand to underserved types** | **17.1%** | 30.1% |
| Require 2× credits for rare types | 16.5% | 34.3% |
| *Today's rules (baseline)* | *16.3%* | *34.1%* |
| Minimum credit price of AUD 3,000 | 16.3% | 50.5% |
| Force the Trust to buy exact like-for-like only | **12.7%** | 33.0% |

Two lessons stand out.

**What helps is keeping demand in the open market.** Making it harder to pay into the fund, and directing a fixed share of obligations to underserved types, are the only two changes that raise coverage. They are also cheap, adding about 3% and 0.6% to total market spending. The NSW pricing regulator, IPART, has already recommended phasing out the fund pay-in option, reasoning from different evidence. The model shows the mechanism behind that advice.

**What sounds rigorous can backfire.** Price floors push more developers into the fund: routing jumps from 34% to 50% with no new direct demand. Requiring the Trust to match ecosystem types exactly sounds like the obvious response to its falling like-for-like rate, yet it does the most damage. Coverage drops to 12.7%, and about a third of the functional markets for threatened communities disappear in simulation, because the Trust can no longer buy anything where the exact type is scarce. Doubling the credits required for rare types barely moves the result, because the problem for rare types is that nobody buys them, not how many credits each sale involves.

## Easier to break than to fix

I want to be straight about the size of these effects. The best intervention lifts coverage by just over one percentage point. The uncertainty ranges of the scenarios overlap, so the ranking holds as an *order* but not as precise magnitudes. The bypass-reduction result also comes from moving the very parameter the model was calibrated on, so it should be read as a sensitivity result rather than an independent estimate.

The asymmetry may be the most important finding. **Coverage is far easier to damage than to improve.** A well-meant rule that ties the Trust's hands takes away 3.6 points. The best positive change adds 1.2. Once demand has settled onto a few cheap types and the liquidity feedback has taken hold, gaps are hard to reverse. Bad procurement rules can cost more coverage than good ones can win back.

That makes timing matter.

## The window is open, but not for long

None of this is specific to Australia. Any compliance offset market built the same way (developers with obligations tied to ecosystem types, a least-cost incentive, a government fund as fallback) carries the same structural risk. That includes England's Biodiversity Net Gain, which is still young enough for its rules to be shaped.

My suggestions are modest:

1. **Measure functional coverage.** Regulators track volume and price. They should also track how many ecosystem types actually sustain a market, because that is the scheme's real purpose.
2. **Keep demand in the open market.** Make paying into a fund the last resort, not the easy path.
3. **Point some demand where the market won't go by itself.** A regulator-directed share for underserved types works much as technology carve-outs did in US renewable energy standards, at a fraction of their cost.
4. **Don't take flexibility away from the safety net** in an attempt to make it more precise.

Offset markets were sold as a way to make sure every ecosystem damaged by development gets something in return. In New South Wales, most do not. The causes can be identified, the policy tools exist, and in NSW the legal authority to use them is already in place. Newer schemes still have time to avoid the same outcome.

---

*This post summarises a working paper, "What would make biodiversity offset markets work across all ecosystem types?", currently under peer review. All data, code and model files are openly available at [github.com/jl-resendiz/biocredit](https://github.com/jl-resendiz/biocredit), and every number above can be reproduced from the public NSW registers with `make all`.*
