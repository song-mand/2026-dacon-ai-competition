# Experiment 28 domain audit

Model-21 OOF macro F1: 0.771408

## Domain summary

| source | rows | accuracy | macro F1 |
|---|---:|---:|---:|
| sim | 64,975 | 0.767218 | 0.775080 |
| au | 5,025 | 0.726169 | 0.649929 |

## sim per-class F1

| action | support | precision | recall | F1 |
|---|---:|---:|---:|---:|
| read_file | 7966 | 0.5283 | 0.5800 | 0.5529 |
| grep_search | 9362 | 0.6806 | 0.5777 | 0.6249 |
| list_directory | 4220 | 0.4337 | 0.6185 | 0.5099 |
| glob_pattern | 5195 | 0.7463 | 0.5798 | 0.6526 |
| edit_file | 10289 | 0.9874 | 0.9892 | 0.9883 |
| write_file | 1403 | 0.9979 | 0.9971 | 0.9975 |
| apply_patch | 4632 | 0.9763 | 0.9773 | 0.9768 |
| run_bash | 4572 | 0.8570 | 0.8143 | 0.8351 |
| run_tests | 4230 | 0.8053 | 0.8617 | 0.8326 |
| lint_or_typecheck | 2002 | 0.7105 | 0.6853 | 0.6977 |
| ask_user | 2607 | 0.7406 | 0.6682 | 0.7026 |
| plan_task | 2510 | 0.7013 | 0.7578 | 0.7285 |
| web_search | 1155 | 0.7420 | 0.7619 | 0.7518 |
| respond_only | 4832 | 1.0000 | 1.0000 | 1.0000 |

## au per-class F1

| action | support | precision | recall | F1 |
|---|---:|---:|---:|---:|
| read_file | 1291 | 0.8630 | 0.6685 | 0.7534 |
| grep_search | 550 | 0.6010 | 0.6491 | 0.6241 |
| list_directory | 109 | 0.2193 | 0.7523 | 0.3395 |
| glob_pattern | 89 | 0.0282 | 0.0225 | 0.0250 |
| edit_file | 882 | 0.8654 | 0.9116 | 0.8879 |
| write_file | 78 | 1.0000 | 0.9872 | 0.9935 |
| apply_patch | 191 | 0.4800 | 0.3770 | 0.4223 |
| run_bash | 496 | 0.8424 | 0.6250 | 0.7176 |
| run_tests | 331 | 0.5694 | 0.8308 | 0.6757 |
| lint_or_typecheck | 281 | 0.8353 | 0.7580 | 0.7948 |
| ask_user | 94 | 0.5797 | 0.4255 | 0.4908 |
| plan_task | 169 | 0.7097 | 0.7811 | 0.7437 |
| web_search | 118 | 0.6179 | 0.6441 | 0.6307 |
| respond_only | 346 | 1.0000 | 1.0000 | 1.0000 |

## AU top confusions

| true | predicted | count | true-class rate |
|---|---|---:|---:|
| read_file | grep_search | 194 | 0.150 |
| read_file | list_directory | 175 | 0.136 |
| run_bash | run_tests | 164 | 0.331 |
| apply_patch | edit_file | 119 | 0.623 |
| grep_search | read_file | 99 | 0.180 |
| grep_search | list_directory | 81 | 0.147 |
| edit_file | apply_patch | 77 | 0.087 |
| read_file | glob_pattern | 54 | 0.042 |
| lint_or_typecheck | run_tests | 44 | 0.157 |
| run_tests | run_bash | 35 | 0.106 |
| glob_pattern | list_directory | 34 | 0.382 |
| glob_pattern | grep_search | 32 | 0.360 |
| ask_user | plan_task | 30 | 0.319 |
| plan_task | web_search | 25 | 0.148 |
| run_bash | lint_or_typecheck | 22 | 0.044 |
| lint_or_typecheck | run_bash | 22 | 0.078 |
| ask_user | web_search | 22 | 0.234 |
| web_search | plan_task | 22 | 0.186 |
| glob_pattern | read_file | 21 | 0.236 |
| run_tests | lint_or_typecheck | 19 | 0.057 |
| web_search | ask_user | 18 | 0.153 |
| list_directory | read_file | 14 | 0.128 |
| grep_search | glob_pattern | 11 | 0.020 |
| plan_task | ask_user | 11 | 0.065 |
| list_directory | grep_search | 9 | 0.083 |
| list_directory | glob_pattern | 4 | 0.037 |
| read_file | edit_file | 3 | 0.002 |
| web_search | list_directory | 2 | 0.017 |
| read_file | run_bash | 1 | 0.001 |
| read_file | lint_or_typecheck | 1 | 0.001 |

## Label-prior ratio AU / SIM

| action | sim | au | ratio |
|---|---:|---:|---:|
| read_file | 0.1226 | 0.2569 | 2.10 |
| grep_search | 0.1441 | 0.1095 | 0.76 |
| list_directory | 0.0649 | 0.0217 | 0.33 |
| glob_pattern | 0.0800 | 0.0177 | 0.22 |
| edit_file | 0.1584 | 0.1755 | 1.11 |
| write_file | 0.0216 | 0.0155 | 0.72 |
| apply_patch | 0.0713 | 0.0380 | 0.53 |
| run_bash | 0.0704 | 0.0987 | 1.40 |
| run_tests | 0.0651 | 0.0659 | 1.01 |
| lint_or_typecheck | 0.0308 | 0.0559 | 1.81 |
| ask_user | 0.0401 | 0.0187 | 0.47 |
| plan_task | 0.0386 | 0.0336 | 0.87 |
| web_search | 0.0178 | 0.0235 | 1.32 |
| respond_only | 0.0744 | 0.0689 | 0.93 |
