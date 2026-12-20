#!/usr/bin/env bash
# Fetch the default recordings or a named set of evaluation clips.
# Cubed Data V1 © 2026 Manas https://github.com/KingBobJoeIV
# https://creativecommons.org/licenses/by-sa/4.0/
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p local-data/cubed-v1
cd local-data/cubed-v1
source_url=https://huggingface.co/datasets/cubed-core/cubed-data-v1/resolve/8389a6784342fdb4437cd12556dc0e92a51b33f2
review=captures/bef12b32179b4409bbb45a032f2fec7a
evaluation=captures/079b18ce0cf14f89bb68fc725e6873db
temp=$(mktemp -d .download.XXXXXXXX)
trap 'if [[ -f "$temp/file" ]]; then unlink "$temp/file"; fi; rmdir "$temp"' EXIT

fetch_sample() {
  local digest="$1" path="$2"
  if [[ ! -e "$path" ]]; then
    mkdir -p "$(dirname "$path")"
    curl --fail --silent --show-error --location --retry 2 "$source_url/$path" -o "$temp/file"
    printf '%s  %s\n' "$digest" "$temp/file" | sha256sum -c --status
    mv -n "$temp/file" "$path"
  fi
  printf '%s  %s\n' "$digest" "$path" | sha256sum -c -
}

fetch_sample 8f366f4c03f327aff08836922c0c35dc44ca744303f96c36c46c53a43b969147 LICENSES/DATASET.md
if [[ "${1:-}" == --validation ]]; then
  fetch_sample cd5bd1f1f31685ac2952427042351bc7a508eccf4f6666f591adb2a6346c4810 "captures/64b59b9fc1944242b511eabac55ed4c2/cube_session.json"
  fetch_sample 5854aac6ab98edbc7ce4787f8c438f654216938c716efd13a3ba9ed03082adf3 "captures/64b59b9fc1944242b511eabac55ed4c2/rights_record.json"
  fetch_sample 91cb89f635270c3ae03ac2ce9d7cbc8f0fdb46ba1040124039f4e471316f9d3f "captures/64b59b9fc1944242b511eabac55ed4c2/scramble.json"
  fetch_sample 04f97b147d361bdb29ccd0ef3ab6a987a2cbdc44e0f43ce0d9c3887f8cb515e0 "captures/64b59b9fc1944242b511eabac55ed4c2/video.mp4"
  fetch_sample 860a98c3ddb3078fec3be361ae947f73c5d92618ccc49090f7f4b6e018ca9a59 "captures/650b09def8214d0693e5060907ed2623/cube_session.json"
  fetch_sample 9d9bbd82b997b941a09985b6da2845e2e10f6f33324f93df90e0248705f9a4e1 "captures/650b09def8214d0693e5060907ed2623/rights_record.json"
  fetch_sample 8efd9e30fd9eb8e0ac7fce30e185a53106c710a5502323ba1a605e9e8d99ffad "captures/650b09def8214d0693e5060907ed2623/scramble.json"
  fetch_sample ee7692a440854c2292f95f5100345c172c8a63473cc915d54d83ca590835c544 "captures/650b09def8214d0693e5060907ed2623/video.mp4"
  fetch_sample c2512a162ff35634223909b9fb9803e85f8b269965c2e7fa723a32b8687bdbf6 "captures/9d59544b03db41ada5593133943e95ac/cube_session.json"
  fetch_sample 7a25b9c2bc845890604c23900149647b064c6961cd13b6e3c9cb190dc20ca842 "captures/9d59544b03db41ada5593133943e95ac/rights_record.json"
  fetch_sample 5b4be66fe65385ac8318b28469b4e8fcd1c1917e4b7f6ebf900b3cb943259bca "captures/9d59544b03db41ada5593133943e95ac/scramble.json"
  fetch_sample c0f6c6099b05780c4879e883680dd3ef4ba9a30645d9fcf6d8be539eca24efd1 "captures/9d59544b03db41ada5593133943e95ac/video.mp4"
  fetch_sample 071edb4f3b322dae4cc9762d96f4efadbd72537015002f6157044fdc76364f17 "captures/6eb1e3f098e941be9a5df2af8d331a25/cube_session.json"
  fetch_sample 8368352c241bc3b7dfe6c911022cf7ea1c2e62a1ce2804347cd1c67fd527bdaa "captures/6eb1e3f098e941be9a5df2af8d331a25/rights_record.json"
  fetch_sample c9703254c0ce7a997f3b0f7c598f4ada2dc30df3d1f0f60f75a19543d49aa989 "captures/6eb1e3f098e941be9a5df2af8d331a25/scramble.json"
  fetch_sample 44e7e3855433f7152eee817267607080a7d3566ad3a413c0a5b22a67f4c87e3e "captures/6eb1e3f098e941be9a5df2af8d331a25/video.mp4"
  fetch_sample e4b69337ce87877f364e741ef0dcbb5bd7130ff4d3d178bb2227dc9b42ec8353 "captures/7dfcf9658ae34453bb7957279cf2b9e0/cube_session.json"
  fetch_sample 9ef1fc9c84db84320b2108eee1f79bc13e710888a6f8e004453dcb19d8419821 "captures/7dfcf9658ae34453bb7957279cf2b9e0/rights_record.json"
  fetch_sample 9519cbfbb95f6f9c45008c7de2209c75cd01a4b0aa697eca46fad581663006cc "captures/7dfcf9658ae34453bb7957279cf2b9e0/scramble.json"
  fetch_sample fe930d4f309b639d0d14f260f5d2c1055cb21fb3248b430f20bee9f83ef3c514 "captures/7dfcf9658ae34453bb7957279cf2b9e0/video.mp4"
  exit 0
fi
if [[ "${1:-}" == --stream ]]; then
  fetch_sample 69ae918f992cb5af9c03e015383c622da2b38a63056db2cb9d6e8fa217ba98a7 "captures/4e8d1cc5d63643d7b7dd9c42393ad3b2/cube_session.json"
  fetch_sample a81633da3dbbad60c0a79c60d1cd3017277723cfe0e1d1fa9cc8b68f6b0be7d5 "captures/4e8d1cc5d63643d7b7dd9c42393ad3b2/rights_record.json"
  fetch_sample a35679a9307fdb53306afd4967d463ad99e037a7d3c22f738c46786a232de76d "captures/4e8d1cc5d63643d7b7dd9c42393ad3b2/scramble.json"
  fetch_sample 2febc01694b695cb0e06ba08f201a94bae5e17271f7771eab3495fe36b22ddd1 "captures/4e8d1cc5d63643d7b7dd9c42393ad3b2/video.mp4"
  fetch_sample 349d15af95f077e9d69cd028d9772578c8f57150063bad57729c62a2f058b212 "captures/513b4b31e3384231b511a84c9d52f241/cube_session.json"
  fetch_sample 63790116bd6eaac57be03ce836b87ecfefaa50a5775476f3215ceb6b8295e612 "captures/513b4b31e3384231b511a84c9d52f241/rights_record.json"
  fetch_sample b807d6245222e74bfd937e70ea14511397196b82067529ef575a84ed9ab0ad04 "captures/513b4b31e3384231b511a84c9d52f241/scramble.json"
  fetch_sample c42f4c212b2744b9292ea663bed0fd20792004c484b687da6fa7b0b3f3684571 "captures/513b4b31e3384231b511a84c9d52f241/video.mp4"
  fetch_sample 2a2b98e2a9794ee7579b9dceff538f496200efc7fdb5441bef67c2596cbc6571 "captures/581da27170754b4083607bd4728ecfde/cube_session.json"
  fetch_sample 52e780cbf2fd9edada3e8623cc7a5f6ef3e325a2708826ae6c50ad963be6aff3 "captures/581da27170754b4083607bd4728ecfde/rights_record.json"
  fetch_sample ab49c35c6274d894a897001bb5383507c6bb69cb2510b0ed4c304a6248ada1d4 "captures/581da27170754b4083607bd4728ecfde/scramble.json"
  fetch_sample 235d8519aeae185ad6b67741b289ad9586fc376a5b1d1aa874f5fe62c332b0df "captures/581da27170754b4083607bd4728ecfde/video.mp4"
  fetch_sample 8014d876862e67db42ab9d0437ea3ab8da7d184557232084d73bad3d19820c8a "captures/5dcaf0519fea4df5bdd86acfcb36de9e/cube_session.json"
  fetch_sample 83d0baf8737b370bb4fb5927990c1ad6ee46518596c4b110b53f1d9a886442f7 "captures/5dcaf0519fea4df5bdd86acfcb36de9e/rights_record.json"
  fetch_sample 23fc7fcd886dddd091e38df94f7125234df1bc850744555d8d145ca4d17a0677 "captures/5dcaf0519fea4df5bdd86acfcb36de9e/scramble.json"
  fetch_sample 1d0f90408a10a16dd92d57726b1683bda5afe0cff14e5d0ed582d3d578af6281 "captures/5dcaf0519fea4df5bdd86acfcb36de9e/video.mp4"
  exit 0
fi
if [[ "${1:-}" == --motion ]]; then
  fetch_sample e0d0c85478b65573cb679fb6ca667382142b06850d75e60057a052bd98da7956 "captures/0565964fe0024ac0a5ad53cd3468940b/cube_session.json"
  fetch_sample 6fd29ee0b3eaa763726d44e7a995c3d813c59309d385967309f667da03a9124e "captures/0565964fe0024ac0a5ad53cd3468940b/rights_record.json"
  fetch_sample d7e25adf1f522eb53c730982d6db6a28d8a199f0b2f0acaadb6feee5d58aa592 "captures/0565964fe0024ac0a5ad53cd3468940b/scramble.json"
  fetch_sample ebf221cb37d17d2084585f798f7efcc0b24f296bc50fd5be0c0e848b0f1d4331 "captures/0565964fe0024ac0a5ad53cd3468940b/video.mp4"
  fetch_sample 90ba49e5d543778cc0fcf447ee9e955c45d6d7e751fb756b79423be3982ee426 "captures/4a465bd78c6e49cc93ee0c01d4976895/cube_session.json"
  fetch_sample 2fc38370b10ce04b42dce0748f7985d8eeae4a9c94f1fa55b7c9078216e318bc "captures/4a465bd78c6e49cc93ee0c01d4976895/rights_record.json"
  fetch_sample ea477146f52ca3a8d8be6e8713061c6ea46097d06c75e96962e772b1659c3bc2 "captures/4a465bd78c6e49cc93ee0c01d4976895/scramble.json"
  fetch_sample cf646b57e11226260ce6dfac16fec7ca5579eea7af501ae4ee10414432c5971a "captures/4a465bd78c6e49cc93ee0c01d4976895/video.mp4"
  fetch_sample f1541d9e7a85f0e833ed54ba194b889d676f18d32a5c289b93c8319e4944ff86 "captures/4c1330a4251a42edbe66a32cd844f174/cube_session.json"
  fetch_sample 02ff9ada64839564cb5f40ddb7bc080494d0f3fab3727bdd71bdec22fb9adec4 "captures/4c1330a4251a42edbe66a32cd844f174/rights_record.json"
  fetch_sample 0e3d06170511082d87d62ce223a2174b7adee6760398b089ec55a0dfe5c70be2 "captures/4c1330a4251a42edbe66a32cd844f174/scramble.json"
  fetch_sample 766520114b882eaa6c7c7a814cd27d2cd5a6af1d8f7e6ed20ac596961df5c33b "captures/4c1330a4251a42edbe66a32cd844f174/video.mp4"
  exit 0
fi

if [[ "${1:-}" == --comparison ]]; then
  fetch_sample 2d84224fe958ef575a34d7a6a01fa00f240598ffef06a6f05e0f252d5bcb3e0b "captures/4477f86709fd40da99b309b473cd6e4e/cube_session.json"
  fetch_sample 99022351704f0cb06f0c8a69583e4c4dd2c6b8631d94c206c9d187b252da762e "captures/4477f86709fd40da99b309b473cd6e4e/rights_record.json"
  fetch_sample 3f5864eb0eef03270e163fcc317f8f41ef3de47b9b89872c4e4abfaaa08efc13 "captures/4477f86709fd40da99b309b473cd6e4e/scramble.json"
  fetch_sample 4d1905c9c63b1bbcde58ab040d36639cd08c07a1bdfdd4af4b6bf84145462aba "captures/4477f86709fd40da99b309b473cd6e4e/video.mp4"
  fetch_sample 4191621dac7992aa0d290709cccccf2fcde4d59693cffe69d70c4b6042c2ec85 "captures/49904e3848a940fe8016673e001260b8/cube_session.json"
  fetch_sample 367f73e9c98d223eaf81d38ee59d874c1dc5f55cf1f2d5385e3759b8b3450e7e "captures/49904e3848a940fe8016673e001260b8/rights_record.json"
  fetch_sample ae6f337889f95d715b897c817ee27b591328c0c2648e4d6e6c6150800e1eff48 "captures/49904e3848a940fe8016673e001260b8/scramble.json"
  fetch_sample bdda876555797590c8034875955ef4c54dcb5b1f56ab0bd396a0387dde2b42b7 "captures/49904e3848a940fe8016673e001260b8/video.mp4"
  exit 0
fi

if [[ "${1:-}" == --holdout ]]; then
  fetch_sample 8a699aa0e44746168bce8f483fd59ec813c25807f000e3bef8c2df43aad87c7b "captures/1d33e099c06c4558a4bdb2514587079c/cube_session.json"
  fetch_sample f8dd8b40c59afcc675a92c5c8ab234fc94279be8d112c2a3b7c518c8f6eb86a5 "captures/1d33e099c06c4558a4bdb2514587079c/rights_record.json"
  fetch_sample 6838ab489800f5b3942cf8dd01ffce8a4cd7861c8f885a30c0b7012fd05385c2 "captures/1d33e099c06c4558a4bdb2514587079c/scramble.json"
  fetch_sample 12de8a02af84b933dda0ec7923396f717f335421bc4a18987bb0c03e4d25d733 "captures/1d33e099c06c4558a4bdb2514587079c/video.mp4"
  fetch_sample 2422075b820dd609984928890cd7c5cd8e7be6ed2a75112887603cf0a08eeb59 "captures/28e5042e6722483ab018f50e958a4f47/cube_session.json"
  fetch_sample b74781ee66a87a87053184e20e3932289514548c742a9c7792a6d4382803bf3b "captures/28e5042e6722483ab018f50e958a4f47/rights_record.json"
  fetch_sample ad3d47ccb8088d2855453ddcc1e58c1b8113681f53154894a02caef9cf313d94 "captures/28e5042e6722483ab018f50e958a4f47/scramble.json"
  fetch_sample 7b158221aa1edf0cb544bc86546a4e8627194fd4c5283a892c392427b1a2f95c "captures/28e5042e6722483ab018f50e958a4f47/video.mp4"
  fetch_sample 2ab6b68faa71f0a770c43fc287121630201ac497ceecad0b5ea31cdc7f49b043 "captures/2a1a7ff77c7b4d2fa6bb4b09b4aeb851/cube_session.json"
  fetch_sample 20ba99b982d28227e7450624311a2d70ff9d83292cedbd0c4a36b51998f82560 "captures/2a1a7ff77c7b4d2fa6bb4b09b4aeb851/rights_record.json"
  fetch_sample 450ead6ba63e1e6d572a924e438bb8408055890e77355921b20edfa1fcd210b6 "captures/2a1a7ff77c7b4d2fa6bb4b09b4aeb851/scramble.json"
  fetch_sample c364c2db31c664f9c2714fe119ce9b58747ec8c9fc82e189603a548dc11db288 "captures/2a1a7ff77c7b4d2fa6bb4b09b4aeb851/video.mp4"
  fetch_sample 043df9141f1efee27f8d7ddc825d59a27228bb207c01d1929ff17ee4e5bb550c "captures/3ba5ddae146a4dd283613621633b5272/cube_session.json"
  fetch_sample 5d38291d7683389fe54c6a8aff1b940d4f42e47096ae85ca45bd79ba2912c8b2 "captures/3ba5ddae146a4dd283613621633b5272/rights_record.json"
  fetch_sample 151cae9879cd97f4b4f442b31309dc84d12b5a7dff79b33d2f159447b4f1cdf1 "captures/3ba5ddae146a4dd283613621633b5272/scramble.json"
  fetch_sample c687ae4eeb86362531a13bb939bcb0d74e91c08f13b24ef2d64d02cc0f550f6a "captures/3ba5ddae146a4dd283613621633b5272/video.mp4"
  exit 0
fi

fetch_sample e743b1bb49efbb2de7cbc0d113b91bd2bb6496a078a1086ce50c49a2a7e8ce2c "$review/rights_record.json"
fetch_sample 1941a640386e833b5941b7389afecac1a0cdbfacd9bca7ce50627db1eca19339 "$review/clip_ble_ground_truth.json"
fetch_sample d18f6d82f23444bfad2361e99d3220f62ec148fd471a5f69861f5b9413e4d12f "$review/video.mp4"
fetch_sample 6b06b9c8a17935563c412e7b7a2e814d43dc5ea015902640ea8a3696fa055bda "$evaluation/rights_record.json"
fetch_sample 106abc779bb8ef3ddc6d6a86a62b4a0b2e5ab115ad1bdfb6b77ee8b1930c3d2f "$evaluation/video.mp4"
fetch_sample 5560e0f6682fe68ed5dc373408f958f43e2f9b1c31a94ea6c781a21003d17388 "$review/scramble.json"
fetch_sample 8555758048649ddf530aa53b3462416dcf2905e300ad69eb4267508f5091e5ca "$evaluation/scramble.json"
fetch_sample 8ce03f480df576e099ef29279a217de7744301b1a08e6e02de201791384d9da6 "$evaluation/cube_session.json"

if [[ "${1:-}" == --extra ]]; then
  extra=captures/140952b1abfa4932932b24ee4ad74c59
  fetch_sample 7c599c433485c88721a33ddef98d4db31320c1ec4bf1987b3cf35875fa09411d "$extra/rights_record.json"
  fetch_sample b417cdea5e04c9487869570f06aabba2bb8422021f25724118a527d9efddd34f "$extra/scramble.json"
  fetch_sample 27d55e9e55fa5e294f50aaa380892f5968273afb9ea978900a7f74558e2fc045 "$extra/cube_session.json"
  fetch_sample 101c2ae4e4711f7ec2a6f2229da6f95113b0fa9fcf8e8b7bc39d1433d02825d2 "$extra/video.mp4"
fi
